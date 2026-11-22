# -*- coding: utf-8 -*-
"""w71631_align — 음성이 라벨보다 짧은 파일의 원인 판별(잘림 vs 시각 어긋남 · 판정 아님 · 탐색용만).
사용: python3 -I w71631_align.py <prep 폴더> <part>
파일마다 화자 채널(st 16 kHz 스테레오) 50 ms 에너지로 음성 구간(채널별 · 파일 안 30% 분위 + 10 dB 위)을 잡고,
라벨 발화(Speaker1 → 채널 0 가정 · 2 → 1)의 활동과 맞춘다:
  ① 시간 배율 s(0.60~1.05 · 0.005 간격) × 이동 b(-3~+3 초 · 0.05) 격자에서 일치도(라벨 활동 프레임 중 해당 채널이 음성인 비율 − 비활동 프레임 중 음성인 비율) 최고점
  ② 배율 1 · 이동 0 에서 앞 1/3 · 뒤 1/3(음성 끝 안쪽) 일치도
잘림이면 s≈1 · 앞뒤 일치도 비슷 · 시각 어긋남이면 s<1 이거나 뒤쪽 일치도가 무너진다. 채널이 뒤바뀌었는지도 함께 본다."""
import sys, os, json
import numpy as np, soundfile as sf
D, P = sys.argv[1:3]
A = json.load(open(f"{D}/audio_{P}.json", encoding="utf-8"))["파일"]
H = 0.05
def act_of(x):
    n = len(x) // 800; e = 10 * np.log10(np.mean(x[: n * 800].reshape(n, 800) ** 2, 1) + 1e-10)
    return e > np.percentile(e, 30) + 10
def lab_act(U, spk, n, s=1.0, b=0.0):
    a = np.zeros(n, bool)
    for t0, t1, sp, _ in U:
        if sp != spk: continue
        i0, i1 = int((t0 * s + b) / H), int((t1 * s + b) / H)
        if i1 > 0 and i0 < n: a[max(i0, 0):min(i1, n)] = True
    return a
def score(vad, U, s, b, swap=False, lo=0, hi=None):
    n = vad.shape[1]; hi = n if hi is None else hi; tot = 0.0
    for c in (0, 1):
        la = lab_act(U, (2 - c) if swap else (c + 1), n, s, b)[lo:hi]; v = vad[c, lo:hi]
        if la.sum() == 0 or (~la).sum() == 0: return np.nan
        tot += v[la].mean() - v[~la].mean()
    return tot / 2
out = []
for f, r in sorted(A.items()):
    L = json.load(open(f"{D}/lab/{f}.json", encoding="utf-8")); U = L["utt"]; last = max(u[1] for u in U)
    x, sr = sf.read(f"{D}/st/{f}.wav", dtype="float32", always_2d=True)
    vad = np.vstack([act_of(x[:, c]) for c in (0, 1)]); n = vad.shape[1]
    base = score(vad, U, 1.0, 0.0); sw = score(vad, U, 1.0, 0.0, swap=True)
    best = (-9, 1, 0)
    for s in np.arange(0.60, 1.0501, 0.005):
        for b in np.arange(-3, 3.001, 0.25):
            v = score(vad, U, s, b)
            if v == v and v > best[0]: best = (v, s, b)
    s0, b0 = best[1], best[2]; fine = best
    for b in np.arange(b0 - 0.25, b0 + 0.2501, 0.05):
        v = score(vad, U, s0, b)
        if v == v and v > fine[0]: fine = (v, s0, b)
    third = n // 3
    out.append({"f": f, "음성 초": r["초"], "라벨 끝": round(last, 2), "짧음": r["초"] < last - 0.5,
                "일치 1·0": round(base, 3), "채널 바꿈": round(sw, 3), "최고": round(fine[0], 3), "배율": round(float(fine[1]), 3), "이동": round(float(fine[2]), 2),
                "앞 1/3": round(score(vad, U, 1.0, 0.0, hi=third), 3), "뒤 1/3": round(score(vad, U, 1.0, 0.0, lo=n - third), 3)})
    print(json.dumps(out[-1], ensure_ascii=False), flush=True)
json.dump(out, open(f"{D}/align_{P}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
for k in (True, False):
    O = [o for o in out if o["짧음"] == k]
    if not O: continue
    m = lambda key: np.nanmedian([o[key] for o in O])
    print("W71631ALIGN", "짧은 파일" if k else "정상 파일", len(O), "일치 중앙", round(m("일치 1·0"), 3), "앞", round(m("앞 1/3"), 3), "뒤", round(m("뒤 1/3"), 3),
          "최고 배율 분포", sorted(round(o["배율"], 3) for o in O)[:: max(1, len(O) // 8)], "채널 바꿈이 더 큰 파일", sum(1 for o in O if o["채널 바꿈"] > o["일치 1·0"]))
print("W71631ALIGNDONE")
