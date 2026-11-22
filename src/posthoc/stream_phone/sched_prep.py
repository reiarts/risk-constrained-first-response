# -*- coding: utf-8 -*-
"""sched_prep — S1 ②층 D칸용 인과 공급 일정 + 합성 EOF fixture(개발 71517).
1. 일정: 묶음 조각마다 단계 c(= 덩어리 c · 프레임 5c..5c+4)의 입력 준비 시각 r_c = a_s(5c+4)(runner.py 공개식 · 음성 · 마스크 · slot 준비의 최댓값).
   폰은 r_c 전에는 단계 c 를 계산하지 않는다(사전 적재 파형이어도 미래 마스크를 먼저 쓰지 않음). 단계 수 = ceil(n/1600) · 넘치는 단계는 마지막 r 사용.
   → bundle_sched.txt(조각마다 한 줄 · 초 · 공백 구분).
2. 합성 fixture(수치 대조 전용 · 정책 평가 제외): 묶음 조각 1 을 13.37초(213,920표본 · 끝 잔여 1,120표본 = 70ms)에서 인위적으로 자름 → 첫 창 불완전 + EOF 잔여.
   실제 조각 EOF 와 섞지 않는다. 서버 S2s 기준값 → s2s/SYN13.npz · 입력 → bundle_syn.f32(a 전체 · b 전체) · 일정 = 음성 시각.
사용(phd-vap1-snap · CPU · /work · /pkg · /out · /o): python3 -I sched_prep.py
"""
import sys, os, json, hashlib
import numpy as np, soundfile as sf, torch
W, PKG, O, OUT = "/work", "/pkg", "/out", "/o"
sys.path.insert(0, PKG); sys.path.insert(0, f"{O}/fx"); sys.path.insert(0, OUT)
from state import Commit, Observed, frames_from_runs
from vap_stream import VapWindow
SR, FR, HOP, PAD, STEP = 16000, 50, 10.0, 0.05, 1600; L = 20 * SR
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
DS = {}
for run in ("cal", "h2run"):
    for l in open(f"{O}/{run}/ds.jsonl", encoding="utf-8"):
        r = json.loads(l); DS[r["piece"]] = r
BUN = json.load(open(f"{OUT}/bundle.json", encoding="utf-8"))["조각"]; NS = [q["n"] for q in json.load(open(f"{OUT}/bundle_index.json", encoding="utf-8"))["index"]]
lines = []; info = []
for i, p in enumerate(BUN):
    r = DS[p["piece"]]; cm = Commit(r["chunk_end"], r["chunk_frames"]); ob = Observed(frames_from_runs(r["act"], cm.n), cm, fixed=True)
    n = NS[i]; nf = int(n / SR * FR) + 1; nsteps = (n + STEP - 1) // STEP
    v = (np.arange(nf) + 1) / 50.0; ii = np.ceil((v + 0.05) / 0.01 - 1e-9).astype(int) - 1
    kk = np.searchsorted(cm.cum, np.clip(ii, 0, cm.n - 1), side="right"); mready = cm.ce[np.clip(kk, 0, len(cm.ce) - 1)]; mready[ii >= cm.n] = cm.ce[-1]
    a_s = np.maximum(np.maximum(v, mready), ob.ready_t)
    rc = [float(a_s[min(5 * c + 4, nf - 1)]) for c in range(nsteps)]
    assert all(b >= a - 1e-12 for a, b in zip(rc, rc[1:])), ("r_c 단조 아님", i)
    aud = [min((c + 1) * STEP, n) / SR for c in range(nsteps)]; d = np.array(rc) - np.array(aud)
    lines.append(" ".join(f"{x:.6f}" for x in rc)); info.append({"p": i, "piece": p["piece"], "단계": nsteps, "slot 준비 초": float(ob.ready_t), "r_c − 음성 도착 p50 · max(초)": [float(np.median(d)), float(d.max())], "r_c 마지막": rc[-1]})
open(f"{OUT}/bundle_sched.txt", "w").write("\n".join(lines) + "\n")
# 2. 합성 fixture
torch.set_num_threads(4); torch.set_num_interop_threads(1)
from turnjudge.vap_adapter import VAP
model = VAP(f"{W}/VoiceActivityProjection", f"{W}/v71/best.pt", "cpu").model.eval()
off = NS[0] * 2; n1 = NS[1]; raw = np.fromfile(f"{OUT}/bundle_in.f32", "<f4", count=2 * n1, offset=off * 4); a1, b1 = raw[:n1], raw[n1:]
NSY = 213920; a, b = a1[:NSY].copy(), b1[:NSY].copy(); dur = NSY / SR; nf = int(dur * FR) + 1
def run_window(a, b):
    Wd = VapWindow(model); outs = []; i = 0
    while i < len(a):
        r = Wd.feed(a[i:i + STEP], b[i:i + STEP]); i += STEP
        if r is not None: outs.append(r)
    outs += Wd.finish(); p0 = np.full(1000, np.nan, np.float32); p1 = p0.copy()
    for j0, q0, q1 in outs: p0[j0:j0 + len(q0)] = q0; p1[j0:j0 + len(q1)] = q1
    return p0, p1
pn = {0: np.full(nf, np.nan, np.float32), 1: np.full(nf, np.nan, np.float32)}
starts = [0.0] + list(np.arange(HOP, max(HOP, dur - HOP) + 1e-6, HOP))
for st in starts:
    a0 = int(st * SR); q0, q1 = run_window(a[a0:a0 + L], b[a0:a0 + L]); f0 = int(st * FR); keep0 = 0 if st == 0.0 else int(HOP * FR)
    for k in range(keep0, 1000):
        if f0 + k < nf: pn[0][f0 + k] = q0[k]; pn[1][f0 + k] = q1[k]
os.makedirs(f"{OUT}/s2s", exist_ok=True); np.savez_compressed(f"{OUT}/s2s/SYN13.npz", p0=pn[0], p1=pn[1], slots=np.array([0, 1], int))
with open(f"{OUT}/bundle_syn.f32", "wb") as fo: fo.write(a.astype("<f4").tobytes()); fo.write(b.astype("<f4").tobytes())
open(f"{OUT}/bundle_syn_n.txt", "w").write(f"{NSY}\n")
nsy = (NSY + STEP - 1) // STEP; open(f"{OUT}/bundle_syn_sched.txt", "w").write(" ".join(f"{min((c + 1) * STEP, NSY) / SR:.6f}" for c in range(nsy)) + "\n")
M = {"일정 규칙": "r_c = a_s(5c+4) · runner.py 공개식 · 폰은 r_c 전 단계 c 계산 금지", "조각": info, "bundle_sched sha256": fsha(f"{OUT}/bundle_sched.txt"),
     "합성": {"출처": f"묶음 조각 1({BUN[1]['piece']}) 앞 {NSY}표본(13.37초) 인위 자름", "끝 잔여 표본": NSY % STEP, "창 시작": [float(s) for s in starts], "유효 프레임": [int(np.isfinite(pn[0]).sum()), nf],
              "용도": "수치 대조 전용 · 정책 평가 제외 · 실제 EOF 와 구분", "bundle_syn sha256": fsha(f"{OUT}/bundle_syn.f32")}, "sched_prep sha256": fsha(__file__)}
json.dump(M, open(f"{OUT}/sched_manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for q in info: print("SCHED", q["p"], q["단계"], round(q["slot 준비 초"], 2), [round(x, 3) for x in q["r_c − 음성 도착 p50 · max(초)"]], flush=True)
print("SYN", M["합성"]["끝 잔여 표본"], M["합성"]["창 시작"], M["합성"]["유효 프레임"], flush=True)
