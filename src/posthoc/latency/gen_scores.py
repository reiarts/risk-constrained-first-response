"""모의 지연 점수 생성(보강 계획 v0.4a) — E0(20초 창 · 2초 격자) · E1(8초 창 · 1초 격자) 개발 전체 cutoff 점수 생성(같은 생성기 · 같은 가중치 v71/best.pt).
③a 의 rt_prep(v2) + RtPlay 창 구성을 개발 전체 실시간 조각(onprep 1,553)으로 일반화한 것이다. 계산 시각이 아니라 점수 값만 만든다(GPU 배치).
조각마다:
  - ds(cal/h2run) · 저장 VAP npz(cal/vap_S2 · h2fx/vap_S2) · onprep tick 의 VAP 특징을 대조해 slot 조건(고정/비고정)을 고른다(rt_prep 과 같은 규칙 · npz slot 이 맞는 조건 중 tick 재현이 많은 것).
  - cutoff c = g, 2g, … ≤ D. c < slot 준비 시각 · 활동 없음 · 준비된 프레임 없음이면 점수 없음(o = −1).
  - 채널 0 = c 까지 확정된 프레임 중 가장 최근에 활동한 slot(동률 slot0 · rt_prep v2 와 같음).
  - j = a_s ≤ c 인 마지막 전역 프레임 · 창 [c − W, c) · 창 안 색인 k = j − (c·50 − W·50) · k < 0 이면 점수 없음.
  - 창 입력 = 원음 × 최종 slot 구간 마스크(±0.05초 · 인과 모델 · prefix 불변 검사 통과 · ③a 와 같음) · 조각 시작 앞은 0.
  - 값 = p_now[:, :, 1][k](상대 차례 확률 · 그 채널 순서 기준).
검사: W = 20 에서 c = 20 인 cutoff 는 원 연구 첫 창 [0, 20) 과 같은 입력이므로 저장 값 P[o][j] 와 같아야 한다(최대 차 보고).
사용(phd-vap1-snap · GPU): python3 gen_scores.py <W 초> <격자 초> <out.pkl> [조각 수 제한]
"""
import json, os, sys, pickle, time
import numpy as np, soundfile as sf, torch
sys.path.insert(0, "/pkg"); sys.path.insert(0, "/online/fx")
from turnjudge.vap_adapter import VAP
from state import Commit, Observed, frames_from_runs
W, GRID, OUT = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]; LIM = int(sys.argv[4]) if len(sys.argv) > 4 else None
ON = "/online"; SR, PAD, POL = 16000, 0.05, "cont35"; L = int(W * SR); NF = int(W * 50)
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(4)
m = VAP("/work/VoiceActivityProjection", "/work/v71/best.pt", dev).model.eval()
P_ON = pickle.load(open(f"{ON}/s32bon/onprep.pkl", "rb"))
if LIM: P_ON = P_ON[:LIM]
DS = {}
for run in ("cal", "h2run"):
    for l in open(f"{ON}/{run}/ds.jsonl", encoding="utf-8"):
        r = json.loads(l); DS[r["piece"]] = r
NPZ = {"cal": f"{ON}/cal/vap_S2", "holdout2": f"{ON}/h2fx/vap_S2"}
def research(r, fixed, nf):
    cm = Commit(r["chunk_end"], r["chunk_frames"]); ob = Observed(frames_from_runs(r["act"], cm.n), cm, fixed=fixed)
    v = (np.arange(nf) + 1) / 50.0; ii = np.ceil((v + 0.05) / 0.01 - 1e-9).astype(int) - 1
    kk = np.searchsorted(cm.cum, np.clip(ii, 0, cm.n - 1), side="right"); mready = cm.ce[np.clip(kk, 0, len(cm.ce) - 1)]; mready[ii >= cm.n] = cm.ce[-1]
    a_s = np.maximum(np.maximum(v, mready), ob.ready_t)
    return cm, ob, a_s
def lgs(s): s = min(max(s, 1e-4), 1 - 1e-4); return float(np.log(s / (1 - s)))
def score_at(ob, a_s, P, t):
    if len(ob.slots) < 2 or t < ob.ready_t: return None
    nf = len(P[0]); fmax = min(nf - 1, int(t * 50)) - 1
    if fmax < 0: return None
    j = int(np.searchsorted(a_s[:fmax + 1], t + 1e-12, side="right")) - 1
    o = 0 if ob.cur(t) == ob.slots[0] else 1
    if j < 0 or np.isnan(P[o][j]): return None
    return round(float(P[o][j]), 4)
def run_batch(xs):
    with torch.no_grad():
        return m.probs(torch.from_numpy(np.stack(xs)).to(dev))["p_now"][:, :, 1].float().cpu().numpy()
res = {"W": W, "격자": GRID, "조각": {}}; stat = {"조각": 0, "slot 2개 미만": 0, "cutoff": 0, "점수": 0, "창 밖(k<0)": 0}; chk = []; t0 = time.time()
for pi, P in enumerate(P_ON):
    pc, src = P["piece"], P["src"]; r = DS[pc]; z = np.load(f"{NPZ[src]}/{pc}.npz"); RP = {0: z["p0"], 1: z["p1"]}; nf = len(RP[0])
    best = None
    for fixed in (False, True):
        cm, ob, a_s = research(r, fixed, nf)
        if [int(s) for s in z["slots"]] != list(ob.slots): continue
        n = mm = 0
        for S in P["sil"][POL]:
            for i, t in enumerate(S["t"]):
                x0 = S["X"][i][0]
                if not np.isfinite(x0): continue
                s = score_at(ob, a_s, RP, float(t)); n += 1
                if s is not None and abs(lgs(s) - x0) < 1e-6: mm += 1
        if best is None or mm > best[1]: best = (fixed, mm, n, cm, ob, a_s)
    stat["조각"] += 1
    if best is None or len(best[4].slots) < 2:
        stat["slot 2개 미만"] += 1; res["조각"][(src, pc)] = {"slots": None, "cuts": np.zeros((0, 5))}; continue
    fixed, mm, n, cm, ob, a_s = best; s0, s1 = ob.slots
    x, sr = sf.read(f"/work/train71517/wav/{pc}.wav", dtype="float32"); x = x[:, 0] if x.ndim > 1 else x; assert sr == SR; N = len(x); D = N / SR
    mk = {}
    for sl in (s0, s1):
        q = np.zeros(N, bool)
        for a, b in ob.segments(sl): q[max(0, int((a - PAD) * SR)):min(N, int((b + PAD) * SR))] = True
        mk[sl] = q
    rows, xs, meta = [], [], []
    for kq in range(1, int(D / GRID + 1e-9) + 1):
        c = round(kq * GRID, 3); stat["cutoff"] += 1
        if c < ob.ready_t: rows.append([c, -1, -1, -1, np.nan]); continue
        nC = int(round(cm.C(c) / 0.01)); la = {sl: (int(np.nonzero(ob.act[sl][:nC])[0][-1]) if nC > 0 and ob.act[sl][:nC].any() else -1) for sl in (s0, s1)}
        if max(la.values()) < 0: rows.append([c, -1, -1, -1, np.nan]); continue
        o = 0 if la[s0] >= la[s1] else 1
        fmax = min(nf - 1, int(c * 50)) - 1; j = int(np.searchsorted(a_s[:fmax + 1], c + 1e-12, side="right")) - 1 if fmax >= 0 else -1
        if j < 0: rows.append([c, -1, -1, -1, np.nan]); continue
        k = j - (int(round(c * 50)) - NF)
        if k < 0: stat["창 밖(k<0)"] += 1; rows.append([c, -1, j, -1, np.nan]); continue
        end = int(round(c * SR)); st = end - L; win = np.zeros((2, L), np.float32)
        order = (s0, s1) if o == 0 else (s1, s0)
        for ch, sl in enumerate(order):
            lo = max(0, st); hi = min(end, N)
            if hi > lo: win[ch, L - (end - lo):L - (end - hi) if end > hi else L] = (x[lo:hi] * mk[sl][lo:hi])
        rows.append([c, o, j, k, np.nan]); xs.append(win); meta.append(len(rows) - 1)
    for b in range(0, len(xs), 32):
        out = run_batch(xs[b:b + 32])
        for q, ridx in enumerate(meta[b:b + 32]):
            rows[ridx][4] = float(out[q][rows[ridx][3]]); stat["점수"] += 1
            if W == 20.0 and abs(rows[ridx][0] - 20.0) < 1e-9 and not np.isnan(RP[rows[ridx][1]][rows[ridx][2]]): chk.append(abs(rows[ridx][4] - float(RP[rows[ridx][1]][rows[ridx][2]])))
    res["조각"][(src, pc)] = {"slots": [int(s0), int(s1)], "fixed": bool(fixed), "tick 재현": [mm, n], "ready_t": float(ob.ready_t), "D": D, "cuts": np.array(rows, float)}
    if pi % 100 == 0: print("GENPROG", pi, len(P_ON), round(time.time() - t0), json.dumps(stat, ensure_ascii=False), flush=True)
res["stat"] = stat; res["c=20 저장 값 대조"] = {"n": len(chk), "최대 차": float(max(chk)) if chk else None}
pickle.dump(res, open(OUT, "wb"), protocol=4)
print("GENDONE", W, GRID, json.dumps(stat, ensure_ascii=False), json.dumps(res["c=20 저장 값 대조"], ensure_ascii=False), round(time.time() - t0), flush=True)
