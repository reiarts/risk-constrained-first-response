# -*- coding: utf-8 -*-
"""prep_bundle — S1 ②층 작은 개발 묶음 준비(개발 71517 · 재학습 없음).
1. 묶음 고정(결과 전 · 이 규칙을 바꾸지 않음): cal · holdout2 각각에서 vap_S2 npz 가 있고 slot 2개인 조각을 길이 3분위로 나눠
   분위마다 2개(seed 20261117) → 12조각. 이름 · 길이 · sha256 을 bundle.json 에 먼저 쓴다.
2. 폰 입력: s36b_stream.chans_of 와 같은 마스크(고정 slot · S2 · PAD 0.05)의 두 채널(slot 순서) → bundle_in.f32 (조각 순서대로 a 전체 · b 전체).
3. 서버 S2s 참조: s36b_stream.piece_stream 과 같은 창 일정(20초 창 · 10초 이동 · 첫 창 전부 · 이후 창 뒤 10초)으로 VapWindow 100ms → s2s/<조각>.npz.
4. ① 층: 저장 S2(vap_S2 npz) ↔ S2s 최대 차 · 4자리 차.
사용(phd-vap1-snap · CPU · /work=vap1 · /pkg · /out=online · /o=출력): python3 prep_bundle.py
"""
import sys, os, json, hashlib, glob
import numpy as np, soundfile as sf, torch
W, PKG, O, OUT = "/work", "/pkg", "/out", "/o"
sys.path.insert(0, PKG); sys.path.insert(0, f"{O}/fx"); sys.path.insert(0, OUT)
from state import Commit, Observed, frames_from_runs
from vap_stream import VapWindow
SR, FR, HOP, PAD = 16000, 50, 10.0, 0.05; L = 20 * SR
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
SRC = {"cal": (f"{O}/cal/ds.jsonl", f"{O}/cal/vap_S2"), "holdout2": (f"{O}/h2run/ds.jsonl", f"{O}/h2fx/vap_S2")}
DS = {}; cand = {}
for s, (dsp, vd) in SRC.items():
    cand[s] = []
    for l in open(dsp, encoding="utf-8"):
        r = json.loads(l); DS[r["piece"]] = (s, r)
        if os.path.exists(f"{vd}/{r['piece']}.npz"): cand[s].append(r["piece"])
def chans(pc):
    s, r = DS[pc]; cm = Commit(r["chunk_end"], r["chunk_frames"]); ob = Observed(frames_from_runs(r["act"], cm.n), cm, fixed=True)
    x, sr = sf.read(f"{W}/train71517/wav/{pc}.wav", dtype="float32"); x = x[:, 0] if x.ndim > 1 else x; nn = len(x)
    if len(ob.slots) != 2: return None, ob.slots, nn / SR
    mk = {c: np.zeros(nn, bool) for c in ob.slots}
    for c in ob.slots:
        for a, b in ob.segments(c): mk[c][max(0, int((a - PAD) * SR)):min(nn, int((b + PAD) * SR))] = True
    s0, s1 = ob.slots
    return (np.where(mk[s0], x, 0).astype(np.float32), np.where(mk[s1], x, 0).astype(np.float32)), ob.slots, nn / SR
# 1. 묶음 고정
rng = np.random.default_rng(20261117); pick = []
for s in ("cal", "holdout2"):
    rows = []
    for pc in sorted(cand[s]):
        i = sf.info(f"{W}/train71517/wav/{pc}.wav"); rows.append((i.frames / i.samplerate, pc))
    rows.sort(); n = len(rows); terc = [rows[:n // 3], rows[n // 3:2 * n // 3], rows[2 * n // 3:]]
    for t in terc:
        idx = rng.permutation(len(t)); k = 0; got = 0
        while got < 2 and k < len(idx):
            d, pc = t[idx[k]]; k += 1; ab, slots, _ = chans(pc)
            if ab is None: continue
            pick.append({"src": s, "piece": pc, "dur": d}); got += 1
B = {"규칙": "cal · holdout2 × 길이 3분위 × 2 · seed 20261117 · slot 2개 · vap_S2 npz 있음", "조각": pick, "합계 초": sum(p["dur"] for p in pick), "prep_bundle sha256": fsha(__file__)}
json.dump(B, open(f"{OUT}/bundle.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("BUNDLE", len(pick), round(B["합계 초"], 1), flush=True)
# 2 · 3 · 4
torch.set_num_threads(4); torch.set_num_interop_threads(1)
from turnjudge.vap_adapter import VAP
model = VAP(f"{W}/VoiceActivityProjection", f"{W}/v71/best.pt", "cpu").model.eval()
os.makedirs(f"{OUT}/s2s", exist_ok=True); fo = open(f"{OUT}/bundle_in.f32", "wb"); idx = []; off = 0; C1 = {}
def run_window(a, b):
    Wd = VapWindow(model); outs = []; i = 0
    while i < len(a):
        r = Wd.feed(a[i:i + 1600], b[i:i + 1600]); i += 1600
        if r is not None: outs.append(r)
    outs += Wd.finish(); p0 = np.full(1000, np.nan, np.float32); p1 = p0.copy()
    for j0, q0, q1 in outs: p0[j0:j0 + len(q0)] = q0; p1[j0:j0 + len(q1)] = q1
    return p0, p1
for p in pick:
    pc = p["piece"]; (a, b), slots, dur = chans(pc); n = len(a)
    fo.write(a.astype("<f4").tobytes()); fo.write(b.astype("<f4").tobytes()); idx.append({"piece": pc, "n": n, "off": off}); off += 2 * n
    nf = int(dur * FR) + 1; pn = {0: np.full(nf, np.nan, np.float32), 1: np.full(nf, np.nan, np.float32)}
    starts = [0.0] + list(np.arange(HOP, max(HOP, dur - HOP) + 1e-6, HOP))
    for st in starts:
        a0 = int(st * SR); q0, q1 = run_window(a[a0:a0 + L], b[a0:a0 + L]); f0 = int(st * FR); keep0 = 0 if st == 0.0 else int(HOP * FR)
        for k in range(keep0, 1000):
            if f0 + k < nf: pn[0][f0 + k] = q0[k]; pn[1][f0 + k] = q1[k]
    np.savez_compressed(f"{OUT}/s2s/{pc}.npz", p0=pn[0], p1=pn[1], slots=np.array(slots, int))
    z = np.load(f"{SRC[p['src']][1]}/{pc}.npz"); c = {}
    for o in (0, 1):
        x, y = z[f"p{o}"].astype(np.float64), pn[o].astype(np.float64); m = np.isfinite(x) & np.isfinite(y)
        c[f"p{o}"] = {"길이 S2 · S2s": [len(x), len(y)], "유효": int(m.sum()), "NaN 위치 불일치": int((np.isfinite(x) != np.isfinite(y)).sum()), "최대차": float(np.abs(x[m] - y[m]).max()) if m.any() else None,
                       "4자리 차": int((np.round(x[m], 4) != np.round(y[m], 4)).sum())}
    c["starts"] = len(starts); C1[pc] = c
fo.close()
json.dump({"index": idx, "slots 순서": "a = slot0 · b = slot1", "f32 sha256": fsha(f"{OUT}/bundle_in.f32")}, open(f"{OUT}/bundle_index.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(C1, open(f"{OUT}/layer1_s2_vs_s2s.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
mx = max(v[k]["최대차"] or 0 for v in C1.values() for k in ("p0", "p1")); d4 = sum(v[k]["4자리 차"] for v in C1.values() for k in ("p0", "p1")); nm = sum(v[k]["NaN 위치 불일치"] for v in C1.values() for k in ("p0", "p1"))
print("PREPDONE 최대차", mx, "4자리 차", d4, "NaN 불일치", nm, flush=True)
