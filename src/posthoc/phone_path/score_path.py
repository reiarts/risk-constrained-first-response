"""score_path — P1 폰 통합 실행 채점 · 대조.
입력: /o/phone/trace<TAG>.jsonl(폰 step · tick 줄) · /o/ref_phone<TAG>.jsonl(ref_path phone 모드 = 같은 입력의 Python 기준기) · onprep(참조 사건 · sp · ri) · S1 D 칸 pkl(/s1/l2_phone_done.pkl).
1. 구현 정확성: (조각, 무음, t) 마다 폰 ↔ 기준기 — tick 집합 · 6열 최대 차(열별) · j · held · s5 · rv · 첫 응답 일치 수.
2. 채점(원 채점기 OnRegion · 폰 X · held 로 F 재생 · 동결 F · θ · 규칙 그대로): 성공 / 22 · R1 · R2 · 응답 수.
   엄격판: 응답 시각 = 폰 응답 명령 시각(그 tick 처리 완료 w1)으로 늦춰 1.5초 창을 다시 본다(hold · 말겹침은 그 tick 기준 그대로).
3. S1 D 칸과 무음별 첫 응답 비교 · tick 처리 지연(완료 − t) 분포 · 단계 svc · 구간 비용.
사용(phd-vap1-snap): python3 -I score_path.py <fdtx_v4.py> <TAG> <out.json>
"""
import json, sys, pickle, collections, hashlib
import numpy as np
FX, TAG, OUT = sys.argv[1:4]
sys.path.insert(0, "/pkg"); sys.path.insert(0, "/out/fx")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; L = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), L)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
load, scorer, cached, make_der, OnRegion = (L[k] for k in ("load", "scorer", "cached", "make_der", "OnRegion")); POL = L["POL"]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
FZ = "/fz"; Fq = [q for q in json.load(open(f"{FZ}/policies.json", encoding="utf-8"))["정책"] if q["키"] == "F"][0]
Dm = pickle.load(open(f"{FZ}/models/{Fq['모형 pkl']}", "rb")); TH = Fq["θ"]
BUN = json.load(open("/o/bundle.json", encoding="utf-8"))["조각"]; NAMES = [p["piece"] for p in BUN]
PH = collections.defaultdict(dict); ST = []
for l in open(f"/o/phone/trace{TAG}.jsonl", encoding="utf-8"):
    q = json.loads(l)
    if q["k"] == "tick": PH[(NAMES[q["p"]], q["sil"])][round(q["t"], 2)] = q
    else: ST.append(q)
RF = collections.defaultdict(dict)
for l in open(f"/o/ref_phone{TAG}.jsonl", encoding="utf-8"):
    q = json.loads(l); RF[(NAMES[q["p"]], q["sil"])][round(q["t"], 2)] = q
R = {"tag": TAG, "trace sha256": fsha(f"/o/phone/trace{TAG}.jsonl"), "score_path sha256": fsha(__file__)}
# 1. 구현 정확성
c = collections.Counter(); colmax = [0.0] * 6; fire_pairs = []
if set(PH) != set(RF): c["무음 집합 다름"] += 1
for k in RF:
    a, b = RF[k], PH.get(k, {})
    if set(a) != set(b): c["tick 집합 다름"] += 1
    for t, qa in a.items():
        qb = b.get(t)
        if qb is None: continue
        c["tick"] += 1
        if qa["j"] != qb["j"]: c["j 다름"] += 1
        if qa["held"] != qb["held"]: c["held 다름"] += 1
        xa, xb = qa["X"], qb["X"]
        if (xa is None) != (xb is None): c["X 유무 다름"] += 1
        elif xa is not None:
            for i in range(6): colmax[i] = max(colmax[i], abs(xa[i] - xb[i]))
        if qa["s5"] != qb["s5"]: c["s5 다름"] += 1
        if qa["rv"] != qb["rv"]: c["rv 다름"] += 1
        if qa["fire"] != qb["fire"]: c["첫 응답 다름"] += 1
R["구현 대조"] = {**dict(c), "6열 최대 차": colmax}
# 2. 채점: onprep 무음에 폰 X · held 를 넣어 원 채점기로
P_ON, _, _ = load(); EV = []; miss = 0; FIRE = {}; LAG = {}
for P in P_ON:
    if P["piece"] not in NAMES: continue
    Q = dict(P); Q["sil"] = dict(P["sil"]); lst = []
    for S in P["sil"][POL]:
        S2 = dict(S); X = np.array(S["X"], float).copy(); H = np.array(S["held"]).copy(); ph = PH.get((P["piece"], S["sil"]), {})
        for i, t in enumerate(S["t"]):
            q = ph.get(round(float(t), 2))
            if q is None: miss += 1; X[i] = np.nan; continue
            X[i] = q["X"] if q["X"] is not None else [np.nan] * 6; H[i] = q["held"]
        S2["X"] = X; S2["held"] = H; lst.append(S2)
    Q["sil"][POL] = lst; EV.append(Q)
R["onprep tick 중 폰 tick 없음"] = miss
f = cached(scorer(Dm["model"], Dm["cols"])); d_ = make_der(Dm["rule"]); cnt = OnRegion(EV, POL, f, d_).count(TH)
R["채점"] = {k: cnt[k] for k in ("s", "h", "sa1.5", "hi", "speech", "fires")}
# 엄격판: 첫 응답 tick 의 명령 지연(w1 − t)만큼 늦춘 시각으로 1.5초 창
best = {}; hi = set(); sp = 0; fires = 0
for P in EV:
    for S in P["sil"][POL]:
        v = f(S); v = np.where(S["held"], np.nan, v); v = d_(S["t"], S["e"], v); vv = np.nan_to_num(v, nan=-1.0); k_ = np.nonzero(vv >= TH)[0]
        if not len(k_): FIRE[(P["piece"], S["sil"])] = None; continue
        i = int(k_[0]); t = float(S["t"][i]); q = PH[(P["piece"], S["sil"])][round(t, 2)]; lag = q["w1_ms"] / 1000.0 - t
        FIRE[(P["piece"], S["sil"])] = t; LAG[(P["piece"], S["sil"])] = lag; fires += 1; sp += int(S["sp"][i]); ri = int(S["ri"][i])
        if ri >= 0:
            t0, g, lab = P["refs"][ri]
            if lab == "hold": hi.add((P["piece"], ri))
            else: best[(P["piece"], ri)] = min(best.get((P["piece"], ri), np.inf), t + lag - t0)
R["채점 엄격판(명령 시각)"] = {"sa1.5": int(sum(1 for x in best.values() if x < 1.5)), "hi": len(hi), "speech": sp, "fires": fires}
# 3. S1 D 칸 비교
Dp = pickle.load(open("/s1/l2_phone_done.pkl", "rb"))["fire"]["F"]; ch = collections.Counter(); dts = []
for k, u in Dp.items():
    v = FIRE.get(k)
    if u is None and v is None: ch["둘 다 무응답"] += 1
    elif u is None: ch["무응답→응답"] += 1
    elif v is None: ch["응답→무응답"] += 1
    elif abs(u - v) < 1e-9: ch["같은 tick"] += 1
    else: ch["tick 바뀜"] += 1; dts.append(v - u)
R["S1 D ↔ P1(F 무음별)"] = {**dict(ch), "바뀐 tick 차": dts}
# 시간
tk = [q for d in PH.values() for q in d.values()]; lat = np.array([q["w1_ms"] - q["t"] * 1000 for q in tk]); dur = np.array([q["w1_ms"] - q["w0_ms"] for q in tk])
def pc_(a): return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max()), "n": int(len(a))}
svc = np.array([q["svc_ms"] for q in ST]); slat = np.array([q["done_ms"] - q["avail_ms"] for q in ST])
R["시간"] = {"tick 명령 지연(완료 − t) ms": pc_(lat), "tick 처리 ms": pc_(dur), "tick 100ms 초과": int((lat > 100).sum()),
            "구간 µs(VAP 선택 + 글 + T8 · 보류 · F + 규칙)": {k: pc_(np.array([q[k] for q in tk]) / 1000.0) for k in ("vap_txt_ns", "hold_ns", "f_ns")},
            "단계 svc ms": pc_(svc), "단계 준비→완료 ms": pc_(slat), "단계 100ms 초과": int((slat > 100).sum()), "ρ": float(svc.sum() / (len(ST) * 100.0)),
            "응답 명령 지연 ms": pc_(np.array(list(LAG.values())) * 1000) if LAG else None}
json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("SCOREPATH", json.dumps({k: R[k] for k in ("구현 대조", "채점", "채점 엄격판(명령 시각)", "S1 D ↔ P1(F 무음별)")}, ensure_ascii=False, default=str), flush=True)
print("SCORETIME", json.dumps(R["시간"], ensure_ascii=False), flush=True)

