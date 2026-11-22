# -*- coding: utf-8 -*-
"""turnjudge.judge — 서버가 부르는 한 덩어리 API(세션마다 하나).

  j = TurnJudge(config_path, assets_dir)          # 모델 3개 load · θ 는 config 의 정책별 값
  j.asr_chunk(e, done, tokens)                    # 사용자 채널 스트리밍 ASR 청크가 끝날 때마다
  j.silence_start(e) / j.speech_start(t)          # 사용자 채널 VAD 이벤트
  d = j.tick(t, s)                                # 0.1초 격자마다 · s = 적응 VAP 점수(4자리) 또는 None
     → {"t", "p", "fire", "defer", "why"}          # defer=True 면 판단층이 판단하지 않음 → 서버 기존 규칙(침묵 700ms)으로 후퇴

고장 모드(config "fallback"): VAP 점수가 없거나, ASR 이 stall_s 초 넘게 청크를 못 냈으면 defer.
  ⚠ ASR 이 죽었을 때 글 점수를 0 으로 채우고 θ 를 그대로 두면 응답이 폭증한다(ablation v2: hold 9.2% · 발화 중 12.1/h · 두 상한 위반).
  ⚠ 정상적인 "빈 글"(최근 20초에 어절 없음)은 학습 때도 있던 상태라 0 점으로 그대로 판단한다 — ASR 고장과 구분한다.
"""
import json
import os

from .combiner import Combiner, logit_s
from .features import TextState
from .policy import Policy
from .t8 import T8Scorer


class TurnJudge:
    def __init__(self, config_path, assets_dir, mode=None):
        cfg = json.load(open(config_path, encoding="utf-8")); self.cfg = cfg
        self.mode = mode or cfg["policy"]["mode"]
        self.t8 = T8Scorer(os.path.join(assets_dir, cfg["assets"]["t8"]["file"]))
        self.comb = Combiner(os.path.join(assets_dir, cfg["assets"]["combiner"]["file"]), cfg["assets"]["combiner"]["arm"])
        self.pol = Policy(cfg["policy"]["theta"][self.mode], self.mode)
        self.text = TextState(); self.stall = float(cfg["fallback"]["asr_stall_s"])

    def asr_chunk(self, e, done, tokens):
        self.text.feed_chunk(e, done, tokens)

    def silence_start(self, e):
        self.pol.silence_start(e)

    def speech_start(self, t):
        self.pol.speech_start(t)

    def tick(self, t, s):
        if s is None:
            return {"t": t, "p": None, "fire": False, "defer": True, "why": "VAP 점수 없음"}
        if not self.text.asr_alive(t, self.stall):
            return {"t": t, "p": None, "fire": False, "defer": True, "why": "ASR 정지(stall)"}
        txt, meta, _ = self.text.query(t)
        x = [logit_s(s), self.t8.score(txt)] + meta
        p = self.comb.p(x)
        return {"t": t, "p": p, "fire": self.pol.tick(t, p), "defer": False, "why": ""}
