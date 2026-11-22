"""S1 — 스트리밍 VAP 폰 처리 시간을 반영한 동결 정책 재생(개발 71517 전체 1,553조각 · 재학습 · 재선택 없음).
원 S2 점수(vap_S2 npz)는 그대로 쓰고 '언제 쓸 수 있느냐'만 바꾼다(③층: 같은 출력의 즉시 공개 ↔ 처리 완료 후 공개).
  원 공개 a_s(f) = max((f+1)/50, 마스크 준비((f+1)/50), slot 준비)  — runner.py 와 같은 식.
  tick t 의 VAP 값 = f ≤ min(nf−1, ⌊50t⌋)−1 이고 a(f) ≤ t 인 가장 최근 프레임 · 순서 cur(t) · logit_s(round(v, 4)) — runner.py 와 같은 선택.
조건:
  S:frame0 : a = a_s(프레임 단위 · 처리 0)  → 원 tick 과 같아야 한다(검증 · 다르면 멈춤).
  S:chunk0 : 0.1초 덩어리 c(프레임 5c..5c+4)를 모아 계산 · 준비 r_c = a_s(5c+4) · 처리 0.
  S:trace  : 시작 = max(r_c, 앞 완료) · 완료 = 시작 + 폰 실측 단계 처리 시간(rt trace 의 svc_ms · 창 위상 맞춤 · 조각마다 seed 로 시작점).
  S:fixN   : 처리 시간 고정 N ms(스트레스 참고).
사용(phd-vap1-snap · CPU): python3 -I s1_replay.py <fdtx_v4.py> <조건> <rt_trace.jsonl> <out.pkl>  (환경 FROZEN=/fz)
"""
import json, sys, pickle, os, time
import numpy as np
FX, COND, TRACE, OUT = sys.argv[1:5]
sys.path.insert(0, "/pkg"); sys.path.insert(0, "/out/fx")
from turnjudge.combiner import logit_s
from state import Commit, Observed, frames_from_runs
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; L = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), L)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
load, scorer, cached, make_der, OnRegion = (L[k] for k in ("load", "scorer", "cached", "make_der", "OnRegion"))
POL, v0p, WAIT = L["POL"], L["v0p_derived"], L["WAIT"][L["POL"]]
t0 = time.time(); P_ON, P_OFF, A = load(); SEED = 20261117
DS = {}
for run in ("cal", "h2run"):
    for l in open(f"/out/{run}/ds.jsonl", encoding="utf-8"):
        r = json.loads(l); DS[r["piece"]] = r
VDIRS = ["/out/cal/vap_S2", "/out/h2fx/vap_S2"]
def npz_of(pc):
    for d in VDIRS:
        p = f"{d}/{pc}.npz"
        if os.path.exists(p): return np.load(p)
    return None
mode = COND.split(":")[1]
SVC = None
import hashlib
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
if mode == "trace":                                                              # 누락 · 빈 · 불연속 · 비유한 · 음수면 멈춤(0 처리로 대체하지 않음)
    if not os.path.exists(TRACE) or os.path.getsize(TRACE) == 0: print("S1STOP trace 없음", flush=True); sys.exit(4)
    TR = [json.loads(l) for l in open(TRACE, encoding="utf-8") if l.strip()]
    if len(TR) < 200 or [q.get("g") for q in TR] != list(range(len(TR))): print("S1STOP trace 행 수 · g 순서 이상", flush=True); sys.exit(4)
    SVC = np.array([q["svc_ms"] for q in TR], float) / 1000.0
    if not np.isfinite(SVC).all() or (SVC <= 0).any(): print("S1STOP trace 값 이상", flush=True); sys.exit(4)
def avail(pc, z, cm, ob, rng):
    nf = len(z["p0"]); v = (np.arange(nf) + 1) / 50.0; ii = np.ceil((v + 0.05) / 0.01 - 1e-9).astype(int) - 1
    kk = np.searchsorted(cm.cum, np.clip(ii, 0, cm.n - 1), side="right"); mready = cm.ce[np.clip(kk, 0, len(cm.ce) - 1)]; mready[ii >= cm.n] = cm.ce[-1]
    a_s = np.maximum(np.maximum(v, mready), ob.ready_t)
    if mode == "frame0": return a_s
    nc = (nf + 4) // 5; r = np.array([a_s[min(5 * c + 4, nf - 1)] for c in range(nc)])
    if mode == "chunk0": done = r
    else:
        done = np.empty(nc); prev = -1e9
        base = 100 * int(rng.integers(0, max(1, len(SVC) // 100 - 2))) if mode == "trace" else 0
        for c in range(nc):
            if mode == "trace": s = float(SVC[(base + c) % len(SVC)])
            elif mode.startswith("fix"): s = float(mode[3:]) / 1000.0
            else: s = 0.0
            st = max(r[c], prev); prev = st + s; done[c] = prev
    a = np.repeat(done, 5)[:nf]
    return a
info = {"조건": COND, "조각": len(P_ON), "trace sha256": fsha(TRACE) if mode == "trace" else None, "동결 policies.json sha256": fsha(os.environ["FROZEN"] + "/policies.json"), "s1_replay sha256": fsha(__file__)}; mism = 0; tot = 0; ages = []; nan_new = 0; rng = np.random.default_rng(SEED)
EV = []
for P in P_ON:
    r = DS[P["piece"]]; cm = Commit(r["chunk_end"], r["chunk_frames"]); ob = Observed(frames_from_runs(r["act"], cm.n), cm, fixed=True); z = npz_of(P["piece"])
    Q = dict(P); Q["sil"] = dict(P["sil"]); lst = []
    if z is None or len(ob.slots) < 2: info["점수 없는 조각"] = info.get("점수 없는 조각", 0) + 1; EV.append(Q); continue
    assert list(ob.slots) == list(z["slots"]), ("slot", P["piece"])
    a = avail(P["piece"], z, cm, ob, rng); Pz = {0: z["p0"], 1: z["p1"]}; nf = len(Pz[0]); s0 = ob.slots[0]
    for S in P["sil"][POL]:
        S2 = dict(S); X = np.array(S["X"], float).copy()
        for i, t in enumerate(S["t"]):
            if not np.isfinite(S["X"][i][0]): continue
            fmax = min(nf - 1, int(t * 50)) - 1; j = int(np.searchsorted(a[:fmax + 1], t + 1e-12, side="right")) - 1 if fmax >= 0 else -1
            o = 0 if ob.cur(float(t)) == s0 else 1
            new = np.nan if j < 0 or np.isnan(Pz[o][j]) else logit_s(round(float(Pz[o][j]), 4))
            tot += 1
            if not np.isfinite(new): nan_new += 1
            elif new != S["X"][i][0]: mism += 1
            if np.isfinite(new): ages.append(t - (j + 1) / 50.0)
            X[i, 0] = new
        S2["X"] = X; lst.append(S2)
    Q["sil"][POL] = lst; EV.append(Q)
info["tick"] = {"대상": tot, "원 값과 다름": mism, "새로 NaN": nan_new, "점수 나이 p50": float(np.median(ages)), "p90": float(np.percentile(ages, 90)), "p99": float(np.percentile(ages, 99))}
print("S1INFO", json.dumps(info, ensure_ascii=False), flush=True)
if mode == "frame0" and (mism or nan_new): print("S1STOP 처리 0 프레임 단위 재구성이 원 tick 과 다름", flush=True); sys.exit(3)
FZ = os.environ["FROZEN"]; POLI = {q["키"]: q for q in json.load(open(f"{FZ}/policies.json", encoding="utf-8"))["정책"]}
out = {}
for key in ("F", "G", "B"):
    q = POLI[key]
    if q["점수"] == "v0":
        def fV0(S):
            X = S["X"][:, :6]; ok = np.isfinite(X).all(1); o_ = np.full(len(X), np.nan); o_[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return o_
        f = cached(fV0); d_ = v0p(1, 0.7, WAIT)
    else:
        Dm = pickle.load(open(f"{FZ}/models/{q['모형 pkl']}", "rb")); f = cached(scorer(Dm["model"], Dm["cols"])); d_ = make_der(Dm["rule"])
    c = OnRegion(EV, POL, f, d_).count(q["θ"]); out[key] = {"U1.5": c["sa1.5"] / c["s"], "R1": c["hi"] / c["h"], "R2/h": c["speech"] / (c["min"] / 60), "응답": c["fires"], "s": c["s"], "sa1.5": c["sa1.5"]}
    print("S1FROZEN", COND, key, round(out[key]["U1.5"] * 100, 2), round(out[key]["R1"] * 100, 3), round(out[key]["R2/h"], 2), out[key]["응답"], flush=True)
pickle.dump({"info": info, "동결": out}, open(OUT, "wb"))
print("S1DONE", round(time.time() - t0), flush=True)
