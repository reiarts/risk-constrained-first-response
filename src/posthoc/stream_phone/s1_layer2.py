"""S1 ②층 — 묶음 12조각에서 점수 원천 × 공개 시각을 바꿔 동결 정책을 재생(개발 71517 · 재학습 · 재선택 없음).
점수 원천 SRC: S2(저장 vap_S2 npz) · S2s(서버 단계 실행 /o/s2s) · phone(폰 인과 일정 실행 출력 /o/phone) · phone1(폰 음성 시각 실행 출력 /o/phone1 · 재현성 대조).
공개 시각 AV : frame0(처리 0 · runner.py 와 같은 a_s · 분석 대조) · done(폰 인과 일정 실행의 실제 완료 시각: 단계 c 를 r_c = a_s(5c+4) 전에는 계산하지 않았고 완료 done_ms 에 공개 ·
              처리 시간을 다시 더해 대기를 누적하지 않는다).
네 칸: A = S2/frame0 · B = S2s/frame0 · C = phone/frame0 · D = phone/done.
보조 칸(사후 추가 · D−C 분해): chunk0 = 단계 c 의 준비 시각 r_c 에 처리 0 으로 공개(5프레임 단계 단위 · 마스크 확정 대기만 반영 · 폰 계산 시간 없음).
출력: 정책별 U1.5 · R1 · R2/h · 응답 수(12조각) · 무음별 첫 응답 tick(정책마다) · tick 값 기록(조건 사이 대조용).
사용(phd-vap1-snap · CPU): python3 -I s1_layer2.py <fdtx_v4.py> <SRC> <AV> <out.pkl>  (환경 FROZEN=/fz · /o 에 bundle.json · s2s/ · phone/ · pieces_trace.jsonl)
멈춤: 묶음 조각이 P_ON 에 없음 · 점수 없음 · slot 불일치 · S2/frame0 가 원 tick 과 다름 · phone trace 누락/불연속/비유한/음수.
"""
import json, sys, pickle, os, time, hashlib
import numpy as np
FX, SRC, AV, OUT = sys.argv[1:5]
assert SRC in ("S2", "S2s", "phone", "phone1") and AV in ("frame0", "chunk0", "done"), (SRC, AV)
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
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m, code=4): print("S1L2STOP", m, flush=True); sys.exit(code)
t0 = time.time(); P_ON, P_OFF, A = load()
BUN = json.load(open("/o/bundle.json", encoding="utf-8"))["조각"]; NAMES = [p["piece"] for p in BUN]
DS = {}
for run in ("cal", "h2run"):
    for l in open(f"/out/{run}/ds.jsonl", encoding="utf-8"):
        r = json.loads(l); DS[r["piece"]] = r
def npz_of(pc):
    if SRC == "S2":
        for d in ("/out/cal/vap_S2", "/out/h2fx/vap_S2"):
            if os.path.exists(f"{d}/{pc}.npz"): return np.load(f"{d}/{pc}.npz")
        return None
    p = f"/o/{ {'S2s': 's2s', 'phone': 'phone', 'phone1': 'phone1'}[SRC]}/{pc}.npz"
    return np.load(p) if os.path.exists(p) else None
DONE = {}; TP = "/o/pieces_trace_sched.jsonl"; RC = [[float(x) for x in l.split()] for l in open("/o/bundle_sched.txt") if l.strip()]
if AV == "done":
    tp = TP
    if not os.path.exists(tp) or os.path.getsize(tp) == 0: stop("trace 없음")
    rows = [json.loads(l) for l in open(tp, encoding="utf-8") if l.strip()]
    for i, pc in enumerate(NAMES):
        R = [q for q in rows if q["p"] == i]
        if not R or [q["g"] for q in R] != list(range(len(R))): stop(f"trace 조각 {i} 행 · g 순서 이상")
        d = np.array([q["done_ms"] for q in R], float) / 1000.0; st_ = np.array([q["start_ms"] for q in R], float) / 1000.0; av = np.array([q["avail_ms"] for q in R], float) / 1000.0
        if not (np.isfinite(d).all() and np.isfinite(st_).all()) or (d <= st_).any(): stop(f"trace 조각 {i} 값 이상")
        if len(R) != len(RC[i]) or np.abs(av - np.array(RC[i])).max() > 1e-3 or (st_ < av - 1e-4).any(): stop(f"trace 조각 {i} 일정 불일치(준비 전 시작 · 단계 수)")
        DONE[pc] = (d, np.array(RC[i]))
def avail(pc, z, cm, ob):
    nf = len(z["p0"]); v = (np.arange(nf) + 1) / 50.0; ii = np.ceil((v + 0.05) / 0.01 - 1e-9).astype(int) - 1
    kk = np.searchsorted(cm.cum, np.clip(ii, 0, cm.n - 1), side="right"); mready = cm.ce[np.clip(kk, 0, len(cm.ce) - 1)]; mready[ii >= cm.n] = cm.ce[-1]
    a_s = np.maximum(np.maximum(v, mready), ob.ready_t)
    if AV == "frame0": return a_s, None
    nc = (nf + 4) // 5; r = np.array([a_s[min(5 * c + 4, nf - 1)] for c in range(nc)])
    if AV == "chunk0": return np.repeat(r, 5)[:nf], np.zeros(nc)
    d, rc = DONE[pc]
    if np.abs(r[:len(rc)] - rc[:nc]).max() > 1e-9: stop(f"r_c 재계산 불일치 {pc}")
    done = np.array([d[min(c, len(d) - 1)] for c in range(nc)]); return np.repeat(done, 5)[:nf], done - r
PB = [P for P in P_ON if P["piece"] in set(NAMES)]
if sorted(P["piece"] for P in PB) != sorted(NAMES): stop("묶음 조각이 P_ON 에 없음")
info = {"점수": SRC, "공개": AV, "조각": len(PB), "bundle sha256": fsha("/o/bundle.json"), "동결 policies.json sha256": fsha(os.environ["FROZEN"] + "/policies.json"), "s1_layer2 sha256": fsha(__file__),
        "trace sha256": fsha(TP) if AV == "done" else None}
EV = []; TICK = {}; TJ = {}; mism = tot = nan_new = 0; ages = []; LAG = []
for P in PB:
    r = DS[P["piece"]]; cm = Commit(r["chunk_end"], r["chunk_frames"]); ob = Observed(frames_from_runs(r["act"], cm.n), cm, fixed=True); z = npz_of(P["piece"])
    if z is None or len(ob.slots) != 2: stop(f"점수 없음 {P['piece']}")
    if list(ob.slots) != list(z["slots"]): stop(f"slot 불일치 {P['piece']}")
    a, lag = avail(P["piece"], z, cm, ob); Pz = {0: z["p0"], 1: z["p1"]}; nf = len(Pz[0]); s0 = ob.slots[0]
    if lag is not None: LAG.extend(lag.tolist())
    Q = dict(P); Q["sil"] = dict(P["sil"]); lst = []
    for S in P["sil"][POL]:
        S2 = dict(S); X = np.array(S["X"], float).copy(); tv = []; jv = []
        for i, t in enumerate(S["t"]):
            if not np.isfinite(S["X"][i][0]): tv.append(np.nan); jv.append(-9); continue
            fmax = min(nf - 1, int(t * 50)) - 1; j = int(np.searchsorted(a[:fmax + 1], t + 1e-12, side="right")) - 1 if fmax >= 0 else -1
            o = 0 if ob.cur(float(t)) == s0 else 1
            new = np.nan if j < 0 or np.isnan(Pz[o][j]) else logit_s(round(float(Pz[o][j]), 4))
            tot += 1
            if not np.isfinite(new): nan_new += 1
            elif new != S["X"][i][0]: mism += 1
            if np.isfinite(new): ages.append(t - (j + 1) / 50.0)
            X[i, 0] = new; tv.append(new); jv.append(j)
        TICK[(P["piece"], S["sil"])] = np.array(tv); TJ[(P["piece"], S["sil"])] = (np.array(S["t"], float), np.array(jv)); S2["X"] = X; lst.append(S2)
    Q["sil"][POL] = lst; EV.append(Q)
info["tick"] = {"대상": tot, "원 값과 다름": mism, "새로 NaN": nan_new, "점수 나이 p50": float(np.median(ages)), "p90": float(np.percentile(ages, 90)), "p99": float(np.percentile(ages, 99))}
if LAG and AV == "done": L_ = np.array(LAG); info["덩어리 지연(준비→완료) ms"] = {"p50": float(np.median(L_) * 1000), "p95": float(np.percentile(L_, 95) * 1000), "p99": float(np.percentile(L_, 99) * 1000), "max": float(L_.max() * 1000), "n": len(L_)}
print("S1L2INFO", json.dumps(info, ensure_ascii=False), flush=True)
if SRC == "S2" and AV == "frame0" and (mism or nan_new): stop("S2 frame0 재구성이 원 tick 과 다름", 3)
FZ = os.environ["FROZEN"]; POLI = {q["키"]: q for q in json.load(open(f"{FZ}/policies.json", encoding="utf-8"))["정책"]}
out = {}; FIRE = {}; SC = {}
for key in ("F", "G", "B"):
    q = POLI[key]
    if q["점수"] == "v0":
        def fV0(S):
            X = S["X"][:, :6]; ok = np.isfinite(X).all(1); o_ = np.full(len(X), np.nan); o_[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return o_
        f = cached(fV0); d_ = v0p(1, 0.7, WAIT)
    else:
        Dm = pickle.load(open(f"{FZ}/models/{q['모형 pkl']}", "rb")); f = cached(scorer(Dm["model"], Dm["cols"])); d_ = make_der(Dm["rule"])
    c = OnRegion(EV, POL, f, d_).count(q["θ"]); out[key] = {"θ": q["θ"], "U1.5": c["sa1.5"] / c["s"], "R1": c["hi"] / c["h"], "R2/h": c["speech"] / (c["min"] / 60), "응답": c["fires"], "s": c["s"], "h": c["h"], "sa1.5": c["sa1.5"], "hi": c["hi"], "speech": c["speech"]}
    fr = {}
    for P in EV:                                                                  # OnRegion.count 와 같은 규칙: held 는 NaN · 파생 · NaN→−1 · 처음 ≥ θ 인 tick
        for S in P["sil"][POL]:
            v = f(S); v = np.where(S["held"], np.nan, v); v = d_(S["t"], S["e"], v); vv = np.nan_to_num(v, nan=-1.0)
            k = np.nonzero(vv >= q["θ"])[0]; fr[(P["piece"], S["sil"])] = float(S["t"][k[0]]) if len(k) else None; SC.setdefault(key, {})[(P["piece"], S["sil"])] = v
    FIRE[key] = fr
    print("S1L2", SRC, AV, key, c["sa1.5"], "/", c["s"], round(out[key]["U1.5"] * 100, 2), "R1", c["hi"], "/", c["h"], "R2", c["speech"], "응답", c["fires"], flush=True)
pickle.dump({"info": info, "동결": out, "fire": FIRE, "tick": TICK, "tick_t_j": TJ, "score": SC}, open(OUT, "wb"))
print("S1L2DONE", round(time.time() - t0), flush=True)
