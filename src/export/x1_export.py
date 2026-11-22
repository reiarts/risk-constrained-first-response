# -*- coding: utf-8 -*-
"""x1_export — 동결 판단층 F · G 의 순수 JSON 내보내기와 원 구현 정답(oracle) 생성(개발 71517 최종 cal 39성분 + 71631 탐색 자료만 · 확인 자료는 쓰지 않음).
하는 일
  ① 최종 F8 · G(GBDT) pkl 의 전체 sha256 을 동결 값과 대조한다(원본은 읽기만 · 마지막에 다시 잰다).
  ② 모형 전체를 **순수 데이터 JSON** 으로 내보낸다. 실수는 float.hex(binary64 왕복). 지원하지 않는 형태(범주 분기 · leaf_logits · 다중 클래스)는 멈춘다.
     F: 노드(깊이 우선 · _collect_all_leaf_weights 와 같은 순서: 오른쪽을 먼저 쌓고 왼쪽을 먼저 꺼냄) · feature · threshold · margin · nan_go_left · 잎 번호 · leaf_probs_ · classes_
     G: 초기 raw(_raw_predict_init) · learning_rate · 나무마다 children_left/right · feature · threshold · value · 입력 float32 캐스팅 · classes_
     공통 계약: 6열 모두 유한할 때만 점수 · p = clip(P[:, classes_ 의 1], 1e-6, 1 − 1e-6) · 점수 = np.round(p, 5) · held → NaN · 시간 규칙 [1, 0.7](cont35 대기 0.35 → 시작 max = 0.7)
              · 무음마다 첫 응답 = 시간 규칙 뒤 값 ≥ θ 인 첫 tick · 9계수(OnRegion.count).
  ③ tick 입력: 자료마다 조각 한 줄(src · piece · comp · min · refs · cont35 무음별 t · e · held · sp · ri · X(6열 hex)).
  ④ 정답: tick 별 F/G 원 확률(hex) · 5자리 점수 · 무음별 첫 응답 index · 성분별 · 전체 9계수(원 OnRegion).
  ⑤ JSON 만으로 다시 계산한 Python 참조판(이식판과 같은 연산 순서)이 원 구현과 비트까지 같은지 · 다르면 최대 차.
사용(분석용 docker 이미지 phd-vap1-snap 안): python3 -I x1_export.py <출력 폴더>
  마운트: /out /work /pkg = 동결 ROOT 사본 · /m = 최종 모형 · /fin = 개발 보정 집합 점수(fincal.pkl · inv_fincal.json) · /w31 = 71631 전처리(읽기 전용) · /b = 71631 평가 스크립트 폴더(w71631_eval.py)"""
import sys, os, json, pickle, hashlib, collections, math, time
import numpy as np
OUT = sys.argv[1]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("X1STOP", m, flush=True); sys.exit(2)
if os.path.exists(OUT) and os.listdir(OUT): stop("출력 폴더가 비어 있지 않음")
os.makedirs(OUT, exist_ok=True)
SHA = {"F": ("E3_F8[k=1,m=0.7].pkl", "fce936cbbae77a41f0ab9215553c227dabddb3241722007ed1fd03c28b604069"),
       "G": ("E3_GBDT[k=1,m=0.7].pkl", "10ac155a13188973345b78d0d3bdf592b563669519edbee99bd1d3b9ce5ab407")}
TH = {"F": 0.27994, "G": 0.33612}; RULE = [1, 0.7]
for k, (n, h) in SHA.items():
    if fsha(f"/m/{n}") != h: stop(f"모형 sha {k}")
FXP = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FXP}
try: exec(compile(open(FXP, encoding="utf-8").read(), FXP, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL, WAIT = F["OnRegion"], F["POL"], F["WAIT"]
if POL != "cont35" or WAIT[POL] != 0.35: stop("정책 · 대기")
D = {k: pickle.load(open(f"/m/{n}", "rb")) for k, (n, _) in SHA.items()}
for k in D:
    if D[k]["cols"] != [0, 1, 2, 3, 4, 5] or list(D[k]["rule"]) != RULE: stop(f"열 · 규칙 {k} {D[k]['cols']} {D[k]['rule']}")
mF, mG = D["F"]["model"][1], D["G"]["model"][1]
hx = float.hex
# ── ② 내보내기 ──
def export_F(m):
    if getattr(m, "leaf_logits_", None) is not None or m.n_classes_ != 2 or (getattr(m, "is_categorical_", None) is not None and m.is_categorical_.any()): stop("F 지원 밖 형태")
    ids2 = {}; stack = [m.tree_]; order = []                          # _collect_all_leaf_weights 와 같은 꺼냄 순서(오른쪽을 먼저 쌓음) → 잎 번호 = 그 순서
    while stack:
        nd = stack.pop(); ids2[id(nd)] = len(order); order.append(nd)
        if not nd.is_leaf:
            if nd.is_categorical: stop("F 범주 분기")
            stack.append(nd.right); stack.append(nd.left)
    out = []; leaf = 0
    for nd in order:
        if nd.is_leaf: out.append({"leaf": leaf}); leaf += 1; continue
        out.append({"f": int(nd.feature), "thr": hx(float(nd.threshold)), "mar": hx(float(nd.margin)), "nanL": bool(nd.nan_go_left), "L": ids2[id(nd.left)], "R": ids2[id(nd.right)]})
    if leaf != m.n_leaves_ or m.leaf_probs_.shape != (leaf, 2): stop("F 잎 수")
    return {"schema": "x1-fuzzy-tree-1", "classes": [int(c) for c in m.classes_], "pos": list(m.classes_).index(1), "n_leaves": leaf, "nodes": out,
            "leaf_probs": [[hx(float(v)) for v in r] for r in m.leaf_probs_], "membership": "z=(x-thr)/mar · mar<1e-12: x<=thr→1 · z<=-1→1 · z<=0→1-0.5(z+1)^2 · z<1→0.5(z-1)^2 · 그 밖 0",
            "row_norm": "probs=Σ_l w_l·leaf_probs[l] (잎 순서) · 행 합>1e-15 이면 나눔", "clip": [hx(1e-6), hx(1 - 1e-6)]}
def export_G(m):
    if m.n_classes_ != 2 or m.estimators_.shape[1] != 1 or m.loss != "log_loss": stop("G 지원 밖 형태")
    init = float(m._raw_predict_init(np.zeros((1, 6), np.float32))[0, 0])
    trees = []
    for e in m.estimators_[:, 0]:
        t = e.tree_
        trees.append({"L": t.children_left.tolist(), "R": t.children_right.tolist(), "f": t.feature.tolist(), "thr": [hx(float(v)) for v in t.threshold], "v": [hx(float(v)) for v in t.value[:, 0, 0]]})
    return {"schema": "x1-gbdt-1", "classes": [int(c) for c in m.classes_], "pos": list(m.classes_).index(1), "init_raw": hx(init), "lr": hx(float(m.learning_rate)), "trees": trees,
            "input": "float32 캐스팅 뒤 double 로 비교 x<=thr → 왼쪽", "raw": "out=init · 나무 순서대로 out += lr·value(잎)", "prob": "p1 = expit(raw) · p0 = 1 − p1 · clip"}
EF, EG = export_F(mF), export_G(mG)
for n, o in (("F.json", EF), ("G.json", EG)): json.dump(o, open(f"{OUT}/{n}", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
# ── ③ 자료 ──
def load_on(p): X = pickle.load(open(p, "rb")); return X[0] if isinstance(X, tuple) else X
P_cal = load_on("/fin/fincal.pkl"); inv = json.load(open("/fin/inv_fincal.json", encoding="utf-8")); comp = {r["file"]: r["component"] for r in inv}
for P in P_cal: P["comp"] = comp[P["piece"]]
src = open("/b/w71631_eval.py", encoding="utf-8").read(); cut = src.index('if os.environ.get("W71631_BUILDONLY") == "1":')
G31 = {"__name__": "w71631_lib", "__file__": "/b/w71631_eval.py"}; sys.argv = ["w71631_eval.py", "x1export", "탐색"]
exec(compile(src[:cut], "/b/w71631_eval.py", "exec"), G31); sys.argv = _a
P_w31 = G31["P31"]
if any(P.get("comp") is None for P in P_w31): stop("71631 성분 없음")
SETS = {"cal": P_cal, "w31": P_w31}
def dump_ticks(name, Ps):
    with open(f"{OUT}/ticks_{name}.jsonl", "w", encoding="utf-8") as fo:
        for P in Ps:
            sil = []
            for S in P["sil"][POL]:
                sil.append({"t": [hx(float(x)) for x in S["t"]], "e": hx(float(S["e"])), "held": [bool(x) for x in S["held"]], "sp": [bool(x) for x in S["sp"]], "ri": [int(x) for x in S["ri"]],
                            "X": [[hx(float(v)) for v in row] for row in S["X"]]})
            fo.write(json.dumps({"src": P["src"], "piece": P["piece"], "comp": P["comp"], "min": hx(float(P["min"])), "refs": [[hx(float(a)), hx(float(g)), l] for a, g, l in P["refs"]], "sil": sil}, ensure_ascii=False) + "\n")
for n, Ps in SETS.items(): dump_ticks(n, Ps)
# ── ④ 정답 ──
p1 = F["p1"] if "p1" in F else None
def raw_prob(M, X): return p1(M, X)                                # clip 포함(fdtx prob → p1)
scF = F["scorer"](D["F"]["model"], D["F"]["cols"]); scG = F["scorer"](D["G"]["model"], D["G"]["cols"]); der = F["make_der"](RULE)
def oracle(name, Ps):
    tot = {}; byc = collections.defaultdict(list)
    for P in Ps: byc[P["comp"]].append(P)
    with open(f"{OUT}/oracle_{name}.jsonl", "w", encoding="utf-8") as fo:
        for P in Ps:
            row = {"src": P["src"], "piece": P["piece"], "sil": []}
            for S in P["sil"][POL]:
                X = S["X"]; ok = np.isfinite(X).all(1); r = {}
                for k, M, sc in (("F", mF, scF), ("G", mG, scG)):
                    pr = np.full(len(X), np.nan)
                    if ok.any(): pr[ok] = np.clip(M.predict_proba(X[ok])[:, list(M.classes_).index(1)], 1e-6, 1 - 1e-6)
                    s5 = sc(S); z = der(S["t"], S["e"], np.where(S["held"], np.nan, s5)); hit = np.flatnonzero(np.nan_to_num(z, nan=-1.0) >= TH[k])
                    r[k] = {"p": [None if not math.isfinite(v) else hx(float(v)) for v in pr], "s5": [None if not math.isfinite(v) else hx(float(v)) for v in s5], "fire": int(hit[0]) if len(hit) else -1}
                row["sil"].append(r)
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    out = {}
    for k, sc in (("F", scF), ("G", scG)):
        c = {"전체": OnRegion(Ps, POL, sc, der).count(TH[k])}
        for cp in sorted(byc): c[cp] = OnRegion(byc[cp], POL, sc, der).count(TH[k])
        out[k] = {a: {kk: (hx(float(v)) if kk == "min" else int(v)) for kk, v in b.items()} for a, b in c.items()}
    return out
ORC = {n: oracle(n, Ps) for n, Ps in SETS.items()}
json.dump(ORC, open(f"{OUT}/oracle_counts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# ── ⑤ JSON 만으로 다시 계산한 Python 참조판(이식판과 같은 연산 순서) ──
def f_from_json(E, x):
    w = [0.0] * E["n_leaves"]; stack = [(0, 1.0)]; N = E["nodes"]
    while stack:
        i, wt = stack.pop(); nd = N[i]
        if "leaf" in nd: w[nd["leaf"]] = wt; continue
        v = x[nd["f"]]; thr = float.fromhex(nd["thr"]); mar = float.fromhex(nd["mar"])
        if math.isnan(v): mu = 1.0 if nd["nanL"] else 0.0
        elif mar < 1e-12: mu = 1.0 if v <= thr else 0.0
        else:
            z = (v - thr) / mar
            mu = 1.0 if z <= -1.0 else (1.0 - 0.5 * (z + 1.0) ** 2 if z <= 0.0 else (0.5 * (z - 1.0) ** 2 if z < 1.0 else 0.0))
        stack.append((nd["R"], wt * (1.0 - mu))); stack.append((nd["L"], wt * mu))
    LP = [[float.fromhex(a) for a in r] for r in E["leaf_probs"]]; p = [0.0, 0.0]
    for l in range(E["n_leaves"]):
        for c in (0, 1): p[c] += w[l] * LP[l][c]
    s = p[0] + p[1]; q = p[E["pos"]] / s if s > 1e-15 else p[E["pos"]]
    return min(max(q, 1e-6), 1 - 1e-6)
def g_from_json(E, x):
    out = float.fromhex(E["init_raw"]); lr = float.fromhex(E["lr"]); xf = [float(np.float32(v)) for v in x]
    for t in E["trees"]:
        i = 0
        while t["L"][i] != -1: i = t["L"][i] if xf[t["f"][i]] <= float.fromhex(t["thr"][i]) else t["R"][i]
        out += lr * float.fromhex(t["v"][i])
    p = 1.0 / (1.0 + math.exp(-out)); q = p if E["pos"] == 1 else 1 - p
    return min(max(q, 1e-6), 1 - 1e-6)
chk = {}
for n, Ps in SETS.items():
    for k, M, fn, E in (("F", mF, f_from_json, EF), ("G", mG, g_from_json, EG)):
        nb = nt = 0; mx = 0.0
        for P in Ps:
            for S in P["sil"][POL]:
                X = S["X"]; ok = np.isfinite(X).all(1)
                if not ok.any(): continue
                ref = np.clip(M.predict_proba(X[ok])[:, list(M.classes_).index(1)], 1e-6, 1 - 1e-6)
                for x, r in zip(X[ok], ref):
                    v = fn(E, [float(a) for a in x]); nt += 1; nb += (v == float(r)); mx = max(mx, abs(v - float(r)))
        chk[f"{n}/{k}"] = {"tick": nt, "비트 같음": nb, "최대 |차|": mx}
for k, (n, h) in SHA.items():
    if fsha(f"/m/{n}") != h: stop(f"모형 sha 가 실행 중 바뀜 {k}")
import sklearn, fuzzydtree
meta = {"script": fsha(os.path.abspath(__file__)), "모형 sha256": {k: h for k, (_, h) in SHA.items()}, "θ": TH, "규칙": RULE, "POL": POL,
        "fdtx": fsha(FXP), "w71631_eval": fsha("/b/w71631_eval.py"), "fincal": fsha("/fin/fincal.pkl"), "inv_fincal": fsha("/fin/inv_fincal.json"),
        "패키지": {"numpy": np.__version__, "sklearn": sklearn.__version__, "fuzzydtree": fsha(fuzzydtree.__file__)}, "산출 sha256": {f: fsha(f"{OUT}/{f}") for f in sorted(os.listdir(OUT))},
        "자료": {n: {"조각": len(Ps), "성분": len({P["comp"] for P in Ps}), "무음": sum(len(P["sil"][POL]) for P in Ps), "tick": sum(len(S["t"]) for P in Ps for S in P["sil"][POL])} for n, Ps in SETS.items()},
        "Python 참조판(JSON 만) 대 원 구현": chk, "F 잎": EF["n_leaves"], "G 나무": len(EG["trees"]), "G 잎": sum(sum(1 for a in t["L"] if a == -1) for t in EG["trees"])}
json.dump(meta, open(f"{OUT}/export_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("X1EXPORTDONE", json.dumps({"자료": meta["자료"], "참조판": chk, "계수 F 전체": {n: ORC[n]["F"]["전체"] for n in ORC}}, ensure_ascii=False), flush=True)
