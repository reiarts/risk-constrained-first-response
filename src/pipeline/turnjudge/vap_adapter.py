# -*- coding: utf-8 -*-
"""turnjudge.vap_adapter — 적응 VAP(v71/best.pt) 점수 s 의 참조 구현 두 가지.

연구 규약(`h2_stream.py`): 두 채널 = [말하던 사람, 상대] · 20초 창 · 10초 이동 · 각 창의 뒤 10초 프레임만 사용(첫 창은 처음부터) ·
  50 프레임/초 · 점수 s(t) = p_now[상대 채널] 의 프레임 int(t·50)−1(한 프레임 당김) · **소수 4자리 반올림**.
  VAP 는 인과(causal) 모델이라 창 안의 뒷부분 음성이 앞 프레임에 영향을 주지 않는다 — 다만 앞쪽 문맥 길이(10~20초)는 창 위치에 따라 다르다.

1) research_rows  : 연구 스트림을 그대로 재현(재생·검증용 · 조각 전체 음성과 분리 구간이 있어야 함).
2) StreamingVAP   : 운영용 — 격자 시각 t 마다 **t 에서 끝나는 20초 창**(앞쪽 문맥 20초 고정 · 미래 0)으로 마지막 프레임 점수를 낸다.
                    연구 값과 문맥 길이가 달라 바이트 일치는 아니다(차이는 자가시험이 잰다).
운영 채널: 말하던 사람 = 사용자 마이크 · 상대 = AI 재생 PCM → s = P(지금 AI 가 말할 차례). 두 번째 채널을 0 으로 두면 연구 조건과 다르다.
"""
import collections
import os
import sys

import numpy as np

SR, FR, W, HOP, STEP, PAD = 16000, 50, 20.0, 10.0, 0.1, 0.05
SPF = SR // FR  # 프레임당 표본 320
S_ROUND = 4


class VAP:
    def __init__(self, vap_root, ckpt, device="cpu"):
        import torch
        self.torch = torch
        sys.path.insert(0, vap_root); cwd = os.getcwd(); os.chdir(vap_root)
        try:
            from vap.model import VapConfig, VapGPT
            c = VapConfig(); c.load_pretrained = 0
            m = VapGPT(c); m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        finally:
            os.chdir(cwd)
        self.dev = device; self.model = m.eval().to(device)

    def pnow(self, batch):
        """batch: (B, 2, L) float32 → (B, 프레임) p_now[:, :, 1]."""
        with self.torch.no_grad():
            return self.model.probs(self.torch.from_numpy(np.ascontiguousarray(batch)).to(self.dev))["p_now"][:, :, 1].cpu().numpy()


def _masks(x, segs, spk):
    nn = len(x); mk = {s: np.zeros(nn, bool) for s in spk}
    for a, b, s in segs:
        if s in mk:
            mk[s][max(0, int((a - PAD) * SR)):min(nn, int((b + PAD) * SR))] = True
    return {0: np.stack([np.where(mk[spk[0]], x, 0), np.where(mk[spk[1]], x, 0)]).astype(np.float32),
            1: np.stack([np.where(mk[spk[1]], x, 0), np.where(mk[spk[0]], x, 0)]).astype(np.float32)}


def top2(segs):
    act = collections.Counter()
    for a, b, s in segs:
        act[s] += b - a
    return [s for s, _ in act.most_common(2)]


def research_rows(vap, x, segs, batch=16):
    """h2_stream.py 의 행 [t, s, sil, cur] 를 그대로 재현(s 는 4자리 반올림 · 화자 2명 미만이면 None)."""
    segs = [(float(a), float(b), int(s)) for a, b, s in segs]; spk = top2(segs)
    if len(spk) < 2:
        return None
    nn = len(x); dur = nn / SR; chans = _masks(x, segs, spk); nf = int(dur * FR) + 1
    pnow = {o: np.full(nf, np.nan, np.float32) for o in (0, 1)}; L = int(W * SR)
    starts = [0.0] + list(np.arange(HOP, max(HOP, dur - HOP) + 1e-6, HOP))
    for o in (0, 1):
        xb = []
        for st in starts:
            a = int(st * SR); seg = chans[o][:, a:a + L]
            if seg.shape[1] < L:
                seg = np.pad(seg, ((0, 0), (0, L - seg.shape[1])))
            xb.append(seg)
        for j in range(0, len(xb), batch):
            out = vap.pnow(np.stack(xb[j:j + batch]))
            for r, st in enumerate(starts[j:j + batch]):
                f0 = int(st * FR); keep0 = 0 if st == 0.0 else int(HOP * FR)
                for k in range(keep0, out.shape[1]):
                    if f0 + k < nf:
                        pnow[o][f0 + k] = out[r, k]
    ends = sorted((b, s) for a, b, s in segs if s in (spk[0], spk[1])); rows = []
    for t in np.arange(0, dur, STEP):
        active = any(a <= t < b for a, b, s in segs)
        last = [s for b, s in ends if b <= t]; cur = last[-1] if last else spk[0]
        lastend = max([b for b, s in ends if b <= t] + [0.0]); sil = 0.0 if active else round(t - lastend, 2)
        o = 0 if cur == spk[0] else 1; fr = min(nf - 1, int(t * FR)) - 1
        if fr < 0:
            rows.append([round(float(t), 2), None, sil, int(cur)]); continue
        v = pnow[o][fr]
        rows.append([round(float(t), 2), None if np.isnan(v) else round(float(v), S_ROUND), sil, int(cur)])
    return {"spk": spk, "rows": rows, "chans": chans}


class StreamingVAP:
    """운영용: 두 채널 음성(같은 시계 · 16 kHz)을 계속 받아 두고, 격자 t 에 t 로 끝나는 20초 창 하나로 점수를 낸다."""

    def __init__(self, vap):
        self.vap = vap; self.L = int(W * SR)

    def score_at(self, ch_speaker, ch_other, t):
        """ch_speaker·ch_other: 세션 시작부터의 1차원 float32 배열(같은 길이 이상). t 초 시점 점수(4자리) 또는 None."""
        fr = int(t * FR) - 1
        if fr < 0:
            return None
        end = (fr + 1) * SPF; a = max(0, end - self.L)
        seg = np.stack([ch_speaker[a:end], ch_other[a:end]]).astype(np.float32)
        if seg.shape[1] < self.L:
            seg = np.pad(seg, ((0, 0), (0, self.L - seg.shape[1])))
        out = self.vap.pnow(seg[None])[0]; k = fr - a // SPF
        v = out[k] if k < len(out) else np.nan
        return None if np.isnan(v) else round(float(v), S_ROUND)
