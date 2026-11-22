# -*- coding: utf-8 -*-
"""turnjudge.features — 스트리밍 ASR 토큰 → 글(마지막 8어절) + 메타 4 (판단층 이식판).

오프라인 특징 추출(`text_states`)의 규칙을 **글자 그대로** 옮긴 스트리밍 판이다.
  - 청크가 끝나면(처리 완료 시각 done) 그 청크의 토큰을 반영한다. 시각 t 에는 done ≤ t 인 청크만 보인다(미래 토큰 0).
  - 어절: 토큰이 '▁' 로 시작하면 새 어절 · 아니면 직전 어절에 붙임 · `<태그>` 토큰은 버림.
  - 어절 끝 시각 = min((누적 프레임 + 1) × 0.08초, 청크 음성 끝 e).
  - 글 = 최근 20초 안에 끝난 어절 중 마지막 8개를 공백으로 이어 구두점 제거(clean).
  - 메타 4 = [conf, text_age, log_words, proc_age]
      conf      = 마지막 3어절 각각의 토큰 확신도 평균의 평균(어절 없으면 0.0)
      text_age  = t − 마지막 어절 끝(어절 없으면 20.0)
      log_words = log(1 + 최근 20초 안 어절 수)  ⚠ 8어절 글의 길이가 아니다
      proc_age  = t − 마지막으로 반영된 청크의 음성 끝 e(청크 없으면 20.0)
  - ★메타는 소수 6자리로 반올림해 돌려준다 — 결합기 학습·θ 보정이 6자리 값 위에서 이뤄졌다.

운영 사용: 채널(사용자 마이크)마다 TextState 하나 · ASR 청크가 끝날 때마다 feed_chunk · 판단 격자(0.1초)마다 query(t).
"""
import re

import numpy as np

FT, CTX, NW = 0.08, 20.0, 8
META_ROUND = 6
TAG = re.compile(r"<[^<>\s]+>")


def clean(s):
    return re.sub(r"[^\w\s]", "", s, flags=re.UNICODE).strip()


class TextState:
    """한 채널의 스트리밍 글 상태. 스레드 안전하지 않음(세션마다 하나)."""

    def __init__(self):
        self._q = []          # 받았지만 아직 반영하지 않은 청크 (e, done, tokens)
        self._qi = 0
        self.W = []           # 어절 [시작, 끝, 글, [확신도], done]
        self.last_e = None    # 마지막으로 반영한 청크의 음성 끝(초)
        self.last_done = None
        self.n_chunks = 0

    def feed_chunk(self, e, done, tokens):
        """청크 하나가 끝났다.
        e: 청크 음성 끝(초 · 세션 시계) · done: 처리 완료 시각(초 · 같은 시계 · 단조 증가)
        tokens: [(누적 프레임 번호, 토큰 문자열, 확신도), ...] — 이 청크에서 나온 순서대로."""
        if self._q and float(done) < self._q[-1][1]:
            raise ValueError("done 은 단조 증가해야 한다")
        self._q.append((float(e), float(done), list(tokens)))

    def _advance(self, t):
        while self._qi < len(self._q) and self._q[self._qi][1] <= t:
            e, done, toks = self._q[self._qi]; self._qi += 1; self.n_chunks += 1
            for cum, pc, pr in toks:
                if TAG.fullmatch(pc.lstrip("▁")):
                    continue
                tt = min((cum + 1) * FT, e)
                if pc.startswith("▁") or not self.W:
                    self.W.append([tt, tt, pc.lstrip("▁"), [pr], done])
                else:
                    w = self.W[-1]; w[1] = tt; w[2] += pc; w[3].append(pr); w[4] = max(w[4], done)
            self.last_e, self.last_done = e, done
        # 메모리 한도: 마지막 어절이 아니고 끝이 t−CTX 보다 이른 어절은 다시는 쓰이지 않는다(t 는 증가만 한다)
        k = 0
        while k < len(self.W) - 1 and self.W[k][1] < t - CTX:
            k += 1
        if k:
            del self.W[:k]

    def query(self, t):
        """시각 t 의 (글, 메타4[6자리], 쓴 토큰의 최대 done). t 는 호출마다 같거나 커야 한다."""
        self._advance(t)
        w = [x for x in self.W if x[1] >= t - CTX and x[2]]
        txt = clean(" ".join(x[2] for x in w[-NW:]))
        conf = float(np.mean([p for x in w[-3:] for p in [np.mean(x[3])]])) if w else 0.0
        age = (t - w[-1][1]) if w else 20.0
        proc = (t - self.last_e) if self.last_e is not None else 20.0
        meta = [round(float(m), META_ROUND) for m in (conf, age, float(np.log1p(len(w))), proc)]
        return txt, meta, max([x[4] for x in w], default=-1.0)

    def asr_alive(self, t, stall_s):
        """ASR 가 살아 있는가 — 마지막 반영 청크 음성 끝이 stall_s 초 안인가(청크를 한 번도 못 받았으면 False)."""
        self._advance(t)
        return self.last_e is not None and (t - self.last_e) <= stall_s
