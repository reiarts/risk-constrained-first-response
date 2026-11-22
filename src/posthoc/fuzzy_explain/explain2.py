# -*- coding: utf-8 -*-
"""explain2 — 판단층 점검(SPEC-EXPLAIN v0.2): D1 결정 계산 기록 · E1 규칙 카드 · E2 G 대리(응답 무음 ID Jaccard) · E3 기여 커버 · E4 단면 진단 · R1 교란 민감도.
자료: cal(442) = 대리 학습 · θ 맞춤 · E4 기준 / holdout2(1,111) = 평가. 보류 · 비유한 tick 은 점수 계산에서 뺀다. 동결 F · G · θ · 규칙.
사용(phd-vap1-snap · /out online · /fz 동결 · /o 출력 · /x F.json): python3 -I explain2.py
"""
import sys, os, json, pickle, hashlib
import numpy as np
FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; L = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), L)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
load, scorer, make_der, phi_of, POL, PROB = L["load"], L["scorer"], L["make_der"], L["phi_of"], L["POL"], L["prob"]
from sklearn.tree import DecisionTreeRegressor
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
FZ = "/fz"; POLI = {q["키"]: q for q in json.load(open(f"{FZ}/policies.json", encoding="utf-8"))["정책"]}
MOD = {k: pickle.load(open(f"{FZ}/models/{POLI[k]['모형 pkl']}", "rb")) for k in ("F", "G")}; TH = {k: POLI[k]["θ"] for k in ("F", "G")}
RULE = MOD["F"]["rule"]; assert RULE == MOD["G"]["rule"] and list(RULE) == [1, 0.7], RULE
DER = make_der(RULE); MF, MG = MOD["F"]["model"], MOD["G"]["model"]
FJ = json.load(open("/x/F.json", encoding="utf-8")); hx = lambda v: float.fromhex(v) if isinstance(v, str) else float(v)
LP = np.array([[hx(v) for v in r] for r in FJ["leaf_probs"]]); NODES = FJ["nodes"]
NAMES = ["VAP logit", "T8 logit", "conf", "text_age", "log_words", "proc_age"]
P_ON, _, _ = load(); CAL = [P for P in P_ON if P["src"] == "cal"]; H2 = [P for P in P_ON if P["src"] == "holdout2"]
R = {"명세": "SPEC-EXPLAIN v0.2", "script": fsha(os.path.abspath(__file__)), "F 모형": POLI["F"]["모형 pkl"], "G 모형": POLI["G"]["모형 pkl"], "θ": TH, "규칙": list(RULE), "조각": {"cal": len(CAL), "holdout2": len(H2)}}
fF, fG = scorer(MF, list(range(6))), scorer(MG, list(range(6)))
def fires(pieces, f, th):
    out = {}
    for P in pieces:
        for S in P["sil"][POL]:
            v = f(S); v = np.where(S["held"], np.nan, v); v = DER(S["t"], S["e"], v); vv = np.nan_to_num(v, nan=-1.0); k = np.nonzero(vv >= th)[0]
            out[(P["piece"], S["sil"])] = float(S["t"][k[0]]) if len(k) else None
    return out
def compare(a, b):
    ka = {k for k, v in a.items() if v is not None}; kb = {k for k, v in b.items() if v is not None}; both = ka & kb; uni = ka | kb
    pa = {(k, a[k]) for k in ka}; pb = {(k, b[k]) for k in kb}; dt = [b[k] - a[k] for k in both]
    return {"응답 무음 ID Jaccard": (len(both) / len(uni)) if uni else None, "응답 수": [len(ka), len(kb)], "양쪽 응답": len(both),
            "양쪽 응답 중 같은 tick 비율": (sum(1 for x in dt if abs(x) < 1e-9) / len(both)) if both else None, "양쪽 응답 시각 차 중앙(초)": float(np.median(dt)) if dt else None,
            "시각까지 정확 일치 Jaccard": (len(pa & pb) / len(pa | pb)) if (pa | pb) else None}
# ── D1 결정 계산 기록 ──
def trace_sil(S, th):
    X = np.asarray(S["X"], float); ok = np.isfinite(X).all(1); n = len(X); W = np.full((n, 8), np.nan)
    if ok.any(): W[ok] = np.asarray(phi_of(MF, X[ok]))
    num = W @ LP[:, 1]; den = W @ LP.sum(1); p = num / np.where(den > 1e-15, den, np.nan); s5 = np.round(p, 5)
    rows = []; fired = False
    for i in range(n):
        held = bool(S["held"][i]); tpass = bool(S["t"][i] >= S["e"] + 0.7 - 1e-9); val = s5[i] if (ok[i] and not held and tpass) else np.nan
        fire = bool((not fired) and np.isfinite(val) and val >= th); prev = fired; fired = fired or fire
        rows.append({"t": float(S["t"][i]), "X": [None if not np.isfinite(x) else float(x) for x in X[i]], "소속도": None if not ok[i] else [float(x) for x in W[i]],
                     "기여 w·p": None if not ok[i] else [float(x) for x in W[i] * LP[:, 1]], "정규화 전 합": None if not ok[i] else [float(num[i]), float(den[i])], "확률": None if not ok[i] else float(p[i]),
                     "5자리": None if not ok[i] else float(s5[i]), "held": held, "시간 규칙 통과": tpass, "규칙 값": None if not np.isfinite(val) else float(val), "이전 교차": prev, "첫 응답": fire})
    return rows, s5
rec = {"tick": 0, "점수 최대 차(기록 ↔ 원 scorer)": 0.0, "5자리 불일치": 0, "응답 불일치": 0, "무음": 0}; FIRE_TR = {}; EX = {"응답": None, "θ 근처 무응답": None, "보류 차단": None, "시간 규칙 차단": None}
base_F = fires(H2, fF, TH["F"])
for P in sorted(H2, key=lambda P: P["piece"]):
    for S in sorted(P["sil"][POL], key=lambda S: S["sil"]):
        rows, s5 = trace_sil(S, TH["F"]); orig = fF(S); m = np.isfinite(orig) & np.isfinite(s5)
        rec["tick"] += len(rows); rec["무음"] += 1
        if m.any(): rec["점수 최대 차(기록 ↔ 원 scorer)"] = max(rec["점수 최대 차(기록 ↔ 원 scorer)"], float(np.abs(orig[m] - s5[m]).max())); rec["5자리 불일치"] += int((orig[m] != s5[m]).sum())
        tf = next((r["t"] for r in rows if r["첫 응답"]), None); key = (P["piece"], S["sil"])
        if tf != base_F[key]: rec["응답 불일치"] += 1
        if tf is not None: FIRE_TR[f"{key[0]}|{key[1]}"] = next(r for r in rows if r["첫 응답"])
        typ = None; rv = [r["규칙 값"] for r in rows if r["규칙 값"] is not None]
        if tf is not None: typ = "응답"
        elif rv and TH["F"] - 0.02 <= max(rv) < TH["F"]: typ = "θ 근처 무응답"
        elif any(r["5자리"] is not None and r["5자리"] >= TH["F"] and r["held"] and r["시간 규칙 통과"] for r in rows): typ = "보류 차단"
        elif any(r["5자리"] is not None and r["5자리"] >= TH["F"] and not r["held"] and not r["시간 규칙 통과"] for r in rows): typ = "시간 규칙 차단"
        if typ and EX[typ] is None: EX[typ] = {"조각": key[0], "무음": key[1], "e": float(S["e"]), "기록": rows}
R["D1 재구성"] = rec
os.makedirs("/o/out_v02", exist_ok=True)
json.dump(EX, open("/o/out_v02/d1_examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open("/o/out_v02/d1_fire_traces.jsonl", "w", encoding="utf-8") as fo:
    for k, v in FIRE_TR.items(): fo.write(json.dumps({"무음": k, **v}, ensure_ascii=False) + "\n")
print("D1", rec, {k: (v["조각"], v["무음"]) if v else None for k, v in EX.items()}, flush=True)
# ── E1 규칙 카드 ──
cards = []
def walk(i, path):
    n = NODES[i]
    if "leaf" in n: cards.append({"잎": n["leaf"], "경로": path, "잎 확률(shift)": float(LP[n["leaf"], 1] / LP[n["leaf"]].sum())}); return
    t, m = hx(n["thr"]), hx(n["mar"]); nm = NAMES[n["f"]]
    node = {"특징": nm, "중심 t": t, "margin m": m, "전이 구간": [t - m, t + m], "결측이면": "왼쪽" if n["nanL"] else "오른쪽"}
    walk(n["L"], path + [{**node, "방향": "왼쪽(≈ ≤ t)"}]); walk(n["R"], path + [{**node, "방향": "오른쪽(≈ > t)"}])
walk(0, [])
Xe, Le = [], []
for P in H2:
    for S in P["sil"][POL]:
        for i in range(len(S["t"])):
            if np.isfinite(S["X"][i]).all() and not S["held"][i] and S["ri"][i] >= 0: Xe.append(S["X"][i]); Le.append(P["refs"][S["ri"][i]][2] != "hold")
Xe = np.array(Xe); We = np.asarray(phi_of(MF, Xe)); ye = np.array(Le, float)
for c in cards:
    w = We[:, c["잎"]]; c["holdout2 소속 질량 비율"] = float(w.sum() / We.sum()); c["사건 구간 tick 소속 가중 shift 비율"] = float((w * ye).sum() / max(w.sum(), 1e-12))
R["E1 카드"] = sorted(cards, key=lambda c: c["잎"]); R["E1 사건 구간 tick"] = int(len(Xe)); R["E1 소속함수"] = "z = (v − t)/m · 왼쪽 소속 = 1(z ≤ −1) · 1 − ½(z+1)²(−1 < z ≤ 0) · ½(z−1)²(0 < z < 1) · 0(z ≥ 1) · 오른쪽 = 1 − 왼쪽 · 결측은 지정 방향 1 · 잎 활성 = 경로 소속의 곱 · p = Σw·p_l / Σw"
print("E1", [(c["잎"], round(c["잎 확률(shift)"], 3), round(c["holdout2 소속 질량 비율"], 3)) for c in R["E1 카드"]], flush=True)
# ── E2 G 대리 ──
def rows_nonheld(pieces, f):
    X, y = [], []
    for P in pieces:
        for S in P["sil"][POL]:
            v = f(S); ok = np.isfinite(S["X"]).all(1) & np.isfinite(v) & ~np.asarray(S["held"], bool); X.append(S["X"][ok]); y.append(v[ok])
    return np.vstack(X), np.concatenate(y)
Xc, yc = rows_nonheld(CAL, fG); nG = sum(v is not None for v in fires(CAL, fG, TH["G"]).values()); base_G = fires(H2, fG, TH["G"]); E2 = {}
for Lv in (4, 8, 16, 32, 64):
    T = DecisionTreeRegressor(max_leaf_nodes=Lv, random_state=20261118).fit(Xc, yc); leaves = np.flatnonzero(T.tree_.children_left == -1)
    lv = sorted(set(np.round(T.tree_.value[leaves].ravel(), 5).tolist())); cand = lv + [lv[-1] + 1.0]
    def fT(S, T=T):
        X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan)
        if ok.any(): out[ok] = np.round(T.predict(X[ok]), 5)
        return out
    best = None
    for th in cand:
        n = sum(v is not None for v in fires(CAL, fT, th).values()); d = abs(n - nG)
        if best is None or d < best[2] or (d == best[2] and th > best[0]): best = (th, n, d)
    E2[str(Lv)] = {"실제 잎 수": int(len(leaves)), "θ_대리": best[0], "cal 목표 응답 수(G)": nG, "cal 대리 응답 수": best[1], "차": best[2], **compare(base_G, fires(H2, fT, best[0]))}
    print("E2", Lv, E2[str(Lv)], flush=True)
R["E2"] = E2; R["E2 주석"] = "사후 진단 · 지정한 CART(5자리 G 점수 목표 · 비보류 tick) · 응답 수 맞춤 θ 규약의 충실도 · 확인 H3(G logit 목표 · 초과 비율 분위 θ)와 같은 곡선 아님 · 하한 증명 아님 · F 는 8잎 규칙 = 모형(수학적 자기 표현)"
# ── E3 ──
X3 = np.array([v["X"] for v in FIRE_TR.values()], float); W3 = np.asarray(phi_of(MF, X3)); C3 = W3 * LP[:, 1][None, :]
p3 = (W3 @ LP[:, 1]) / (W3 @ LP.sum(1)); s3 = np.round(p3, 5); o3 = np.round(PROB(MF, X3).astype(float), 5)
kc = np.array([int(np.searchsorted(np.cumsum(np.sort(r)[::-1]), 0.9 * r.sum() - 1e-12) + 1) for r in C3])
R["E3"] = {"응답": int(len(X3)), "양성 점수 기여 90% 커버 잎 수 분포": {str(k): int((kc == k).sum()) for k in range(1, 9)}, "중앙": float(np.median(kc)), "8잎 재구성 5자리 불일치": int((s3 != o3).sum())}
print("E3", R["E3"], flush=True)
# ── E4 ──
rng = np.random.default_rng(20261118); base = Xc[rng.choice(len(Xc), 400, replace=False)]; E4 = {}
TR_RANGES = {j: [(hx(n["thr"]) - hx(n["mar"]), hx(n["thr"]) + hx(n["mar"])) for n in NODES if "leaf" not in n and n["f"] == j] for j in (0, 1)}
for j in (0, 1):
    lo, hi = np.percentile(Xc[:, j], 1), np.percentile(Xc[:, j], 99); grid = np.linspace(lo, hi, 161)
    for k, M_ in (("F", MF), ("G", MG)):
        viol = []; amt = []
        for b in base:
            Z = np.repeat(b[None, :], len(grid), 0); Z[:, j] = grid; p = PROB(M_, Z); d = np.diff(p); bad = d < -1e-4
            if bad.any(): viol.append(grid[1:][bad]); amt.append(float(-d[bad].sum()))
        allx = np.concatenate(viol) if viol else np.array([]); e = {"격자 범위(cal 1~99 분위)": [float(lo), float(hi)], "감소 구간이 있는 기준행 비율": len(viol) / len(base),
                                                                  "감소량 합 중앙(해당 행)": float(np.median(amt)) if amt else 0.0, "감소 위치 분위(5 · 50 · 95)": [float(np.percentile(allx, q)) for q in (5, 50, 95)] if len(allx) else None}
        if k == "F" and len(allx): e["감소 위치 중 이 특징 분할 노드의 전이 구간 안 비율"] = float(np.mean([any(a <= x <= b2 for a, b2 in TR_RANGES[j]) for x in allx])); e["전이 구간"] = TR_RANGES[j]
        E4[f"{NAMES[j]} · {k}"] = e
R["E4"] = E4; print("E4", E4, flush=True)
# ── R1 ──
def perturbed(pieces, kind, sig, rr):
    out = []
    for P in pieces:
        Q = dict(P); Q["sil"] = dict(P["sil"]); lst = []
        for S in P["sil"][POL]:
            S2 = dict(S); X = np.array(S["X"], float).copy(); ok = np.isfinite(X).all(1)
            if kind in ("VAP", "둘 다"): X[ok, 0] += rr.normal(0, sig, ok.sum())
            if kind in ("T8", "둘 다"): X[ok, 1] += rr.normal(0, sig, ok.sum())
            if kind == "VAP 3자리":
                p = 1 / (1 + np.exp(-X[ok, 0])); p = np.clip(np.round(p, 3), 1e-4, 1 - 1e-4); X[ok, 0] = np.log(p / (1 - p))
            S2["X"] = X; lst.append(S2)
        Q["sil"][POL] = lst; out.append(Q)
    return out
def change(a, b):
    n = len(a); resp = [k for k, v in a.items() if v is not None]; non = [k for k, v in a.items() if v is None]; both = [k for k in resp if b[k] is not None]
    return {"전체 변화율": sum(1 for k in a if a[k] != b[k]) / n, "응답 소실률": (sum(1 for k in resp if b[k] is None) / len(resp)) if resp else None,
            "응답 발생률": (sum(1 for k in non if b[k] is not None) / len(non)) if non else None, "양쪽 응답 같은 tick 비율": (sum(1 for k in both if abs(a[k] - b[k]) < 1e-9) / len(both)) if both else None}
R1 = {}
for kind, sigs in (("VAP", (0.05, 0.1, 0.2)), ("T8", (0.05, 0.1, 0.2)), ("둘 다", (0.05, 0.1, 0.2)), ("VAP 3자리", (0,))):
    for sig in sigs:
        reps = 1 if kind == "VAP 3자리" else 20; acc = {"F": [], "G": []}
        for r_ in range(reps):
            PP = perturbed(H2, kind, sig, np.random.default_rng(20261118 + r_))
            acc["F"].append(change(base_F, fires(PP, scorer(MF, list(range(6))), TH["F"]))); acc["G"].append(change(base_G, fires(PP, scorer(MG, list(range(6))), TH["G"])))
        def agg(lst):
            return {k: (None if any(d[k] is None for d in lst) else [float(np.mean([d[k] for d in lst])), float(min(d[k] for d in lst)), float(max(d[k] for d in lst))]) for k in lst[0]}
        R1[f"{kind} σ{sig}"] = {"반복": reps, "F": agg(acc["F"]), "G": agg(acc["G"])}; print("R1", kind, sig, R1[f"{kind} σ{sig}"], flush=True)
R["R1"] = R1; R["R1 기준"] = {"무음": len(base_F), "F 응답": sum(v is not None for v in base_F.values()), "G 응답": sum(v is not None for v in base_G.values())}
json.dump(R, open("/o/out_v02/explain_v02.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); print("EXPLAIN2DONE", flush=True)
