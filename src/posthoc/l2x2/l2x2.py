# -*- coding: utf-8 -*-
"""l2x2 — 공통 조건 2×2(SPEC-2X2.md v0.1 · 결과 전 고정): 글 신호 {T8, 32B} × 판단층 {LR, F8} · 개발 71517 5겹 · 네 head 모두 새로 적합.
행 · 대응 · 평가는 l2_fold_small 과 같고(실시간 fit 사건별 첫 tick · 가중 없음 · OnRegion · sel · 자기 λ*), 학습기는 fdtx(fit_one · inner · prob)를 그대로 쓴다.
열 = [VAP logit · 글 신호 · conf · text_age · log_words · proc_age] · 빈 글 두 쪽 0 · 시간 규칙 v0p(1, 0.7, 0.35).
사용(phd-vap1-snap · /work vap1 · /pkg · /out online · /st st_run · /l2 l2_rt · /o 출력): python3 -I l2x2.py   (환경 L2F_SC = 32B 점수 파일 쉼표)
"""
import sys, os, json, math, pickle, hashlib, collections
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, A0, B0, G, POL, addc, ext_fail = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"], F["addc"], F["ext_fail"]; WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
fit_one, inner, prob = F["fit_one"], F["inner"], F["prob"]
SCF = os.environ["L2F_SC"].split(","); SC = {}
for p in SCF:
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in SC: raise SystemExit(f"X2STOP 점수 중복 {r['id']}")
        if not (math.isfinite(r["p"]) and 0 <= r["p"] <= 1): raise SystemExit(f"X2STOP 점수 범위 {r}")
        SC[r["id"]] = r["p"]
lg = lambda p: float(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))))
P_ON, _, A = F["load"](); OP = {(P["src"], P["piece"]): P for P in P_ON}; TT = {}
for l in open("/st/l2/tick_text.jsonl", encoding="utf-8"):
    r = json.loads(l); TT[(r["src"], r["piece"])] = {j: row for j, row in r["p"]}
if set(TT) != set(OP): raise SystemExit("X2STOP 조각 목록")
ROWS = {}  # id(S) → (idx, X_T8(n,6), X_32B(n,6))
for key, P in OP.items():
    for j, S in enumerate(P["sil"][POL]):
        row = TT[key][j]
        if len(row) != len(S["t"]): raise SystemExit(f"X2STOP tick 수 {key} {j}")
        X = S["X"]; ok = np.isfinite(X).all(1); idx, xt, xl = [], [], []
        for q in range(len(X)):
            if not ok[q] or row[q] is None: continue
            fid, emp = row[q]
            if not emp and fid not in SC: raise SystemExit(f"X2STOP 점수 누락 {fid}")
            pL = 0.5 if emp else SC[fid]; rest = [float(v) for v in X[q, 2:6]]
            idx.append(q); xt.append([float(X[q, 0]), float(X[q, 1])] + rest); xl.append([float(X[q, 0]), lg(pL)] + rest)
        ROWS[id(S)] = (np.array(idx, np.int64), np.array(xt, float).reshape(-1, 6), np.array(xl, float).reshape(-1, 6))
def train_rows(pieces):
    XT, XL, Y, Gc = [], [], [], []; skip = collections.Counter()
    for P in pieces:
        first = {}
        for S in P["sil"][POL]:
            for q, (t, k) in enumerate(zip(S["t"], S["ri"])):
                if k < 0: continue
                t0 = P["refs"][k][0]
                if t >= t0 + 0.3 - 1e-9 and (k not in first or t < first[k][0]): first[k] = (t, S, q)
        for k, (t, S, q) in first.items():
            if S["held"][q]: skip["보류"] += 1; continue
            idx, xt, xl = ROWS[id(S)]; w = np.flatnonzero(idx == q)
            if len(w) == 0: skip["특징 · 글 상태 없음"] += 1; continue
            XT.append(xt[w[0]]); XL.append(xl[w[0]]); Y.append(int(P["refs"][k][2] != "hold")); Gc.append(P["comp"])
        skip["사건 tick 없음"] += len(P["refs"]) - len(first)
    return np.array(XT), np.array(XL), np.array(Y), np.array(Gc, object), dict(skip)
CELLS = [("T8", "LR"), ("T8", "F8"), ("32B", "LR"), ("32B", "F8")]; GRID_F8 = [{"mms": 0.4, "L": 8}, {"mms": 1.0, "L": 8}]
def scorer(M, txt):
    C = {}
    def f(S):
        k_ = id(S)
        if k_ not in C:
            idx, xt, xl = ROWS[k_]; out = np.full(len(S["t"]), np.nan)
            if len(idx): out[idx] = np.round(prob(M, xt if txt == "T8" else xl).astype(float), 5)
            C[k_] = out
        return C[k_]
    return f
HK, HINFO = {}, {}
for K in range(5):
    role = A["역할"][str(K)]; fitOn = [P for P in P_ON if role[P["comp"]] == "fit"]
    XT, XL, Y, Gc, sk = train_rows(fitOn)
    if len(Y) < 100 or Y.min() == Y.max(): raise SystemExit(f"X2STOP 겹 {K} 학습 행 {len(Y)}")
    w = np.ones(len(Y)); HK[K] = {}; info = {"학습 행": int(len(Y)), "shift": int(Y.sum()), "건너뜀": sk}
    for txt, hd in CELLS:
        X = XT if txt == "T8" else XL
        if hd == "LR": M = fit_one("lr", {}, X, Y, w); cfg = None
        else: cfg, ll = inner("fdt", GRID_F8, X, Y, w, w, Gc); M = fit_one("fdt", cfg, X, Y, w); info[f"{txt}+F8 inner"] = ll
        HK[K][(txt, hd)] = M; info[f"{txt}+{hd} cfg"] = cfg
    HINFO[str(K)] = info; print("X2HEAD", K, info["학습 행"], info["shift"], sk, {k: v for k, v in info.items() if "cfg" in k}, flush=True)
OUT = {"script": fsha(os.path.abspath(__file__)), "fdtx": fsha(FX), "점수 파일": {p: fsha(p)[:16] for p in SCF}, "tick_text": fsha("/st/l2/tick_text.jsonl")[:16], "head": HINFO, "칸": {}}; PER = []
der = v0p(1, 0.7, WAIT)
for txt, hd in CELLS:
    cell = f"{txt}+{hd}"; R = {"PER": {str(l): {} for l in G}, "self_v": {str(l): [] for l in G}}
    for K in range(5):
        f = scorer(HK[K][(txt, hd)], txt); role = A["역할"][str(K)]; cal = [P for P in P_ON if role[P["comp"]] == "cal"]; byc = collections.defaultdict(list)
        for P in P_ON:
            if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
        asg = F["split_cal"](P_ON, role); half = {h: [P for P in cal if asg[P["comp"]] == h] for h in "AB"}
        AG = OnRegion(cal, POL, f, der).aggs(); AGh = {h: OnRegion(half[h], POL, f, der).aggs() for h in "AB"}; RO = {c: OnRegion(Ps, POL, f, der) for c, Ps in byc.items()}; RH = {h: OnRegion(half[h], POL, f, der) for h in "AB"}
        for lam in G:
            b, _ = sel(AG, lam * A0, lam * B0); th = b["θ"] if b else None
            for c_, Rg in RO.items():
                cc = Rg.count(th); R["PER"][str(lam)][c_] = cc; PER.append({"칸": cell, "λ": str(lam), "겹": K, "성분": c_, **{k_: cc[k_] for k_ in ("s", "sa1.5", "h", "hi", "speech", "min", "fires")}})
            for s_, d_ in (("A", "B"), ("B", "A")):
                bb, _ = sel(AGh[s_], lam * A0, lam * B0); R["self_v"][str(lam)].append(ext_fail(RH[d_].count(bb["θ"] if bb else None)))
    pooled = {}
    for lam in G:
        tot = {}
        for cc in R["PER"][str(lam)].values(): addc(tot, cc)
        pooled[str(lam)] = {"U1.5": tot["sa1.5"] / tot["s"], "R1": tot["hi"] / tot["h"], "R2/h": tot["speech"] / (tot["min"] / 60), "응답": tot["fires"], "두 상한": not ext_fail(tot), "자기 v": float(np.mean(R["self_v"][str(lam)]))}
    ok_ = [l for l in G if np.mean(R["self_v"][str(l)]) <= 0.10 + 1e-12]; ls = max(ok_) if ok_ else None
    OUT["칸"][cell] = {"pooled": pooled, "자기 λ*": ls}
    print("X2EVAL", cell, {l: round(pooled[l]["U1.5"], 4) for l in ("1.0", "0.7", "0.5", "0.4")}, "λ*", ls, flush=True)
# 대비(성분 대응 재표집 · 각 칸 자기 λ* / 공통 λ 0.5)
K7 = ("s", "sa1.5", "h", "hi", "speech", "min", "fires")
def mat(cell, lam):
    d = collections.defaultdict(lambda: np.zeros(7))
    for r in PER:
        if r["칸"] == cell and r["λ"] == str(lam): d[r["성분"]] += np.array([r[k] for k in K7], float)
    return d
def met(m): return np.array([m[1] / m[0], m[3] / m[2], m[4] / (m[5] / 60)])
CON = {"글(32B−T8)|LR": [("32B+LR", 1), ("T8+LR", -1)], "글(32B−T8)|F8": [("32B+F8", 1), ("T8+F8", -1)], "판단층(F8−LR)|T8": [("T8+F8", 1), ("T8+LR", -1)],
       "판단층(F8−LR)|32B": [("32B+F8", 1), ("32B+LR", -1)], "대각(T8+F8)−(32B+LR)": [("T8+F8", 1), ("32B+LR", -1)]}
OUT["대비"] = {}
for mode in ("자기 λ*", "공통 λ=0.5"):
    lam = {c: (OUT["칸"][c]["자기 λ*"] if mode == "자기 λ*" else 0.5) for c in OUT["칸"]}
    if any(v is None for v in lam.values()): OUT["대비"][mode] = "자기 λ* 없음"; continue
    M = {c: mat(c, lam[c]) for c in OUT["칸"]}; C = sorted(set.intersection(*[set(M[c]) for c in M])); Ar = {c: np.array([M[c][x] for x in C]) for c in M}
    rng = np.random.default_rng(20261117); IDX = [rng.integers(0, len(C), len(C)) for _ in range(10000)]; res = {"λ": lam, "성분": len(C)}
    def eff(sel_):
        return sum(sg * met(Ar[c][sel_].sum(0)) for c, sg in terms)
    for nm, terms in CON.items():
        d = sum(sg * met(Ar[c].sum(0)) for c, sg in terms); bs = np.array([sum(sg * met(Ar[c][i].sum(0)) for c, sg in terms) for i in IDX])
        lo, hi = np.quantile(bs, .025, 0), np.quantile(bs, .975, 0); res[nm] = {"U1.5 %p": [d[0] * 100, lo[0] * 100, hi[0] * 100], "R1 %p": [d[1] * 100, lo[1] * 100, hi[1] * 100], "R2/h": [d[2], lo[2], hi[2]]}
    a = sum(sg * met(Ar[c].sum(0)) for c, sg in CON["글(32B−T8)|F8"]) - sum(sg * met(Ar[c].sum(0)) for c, sg in CON["글(32B−T8)|LR"])
    bs = np.array([sum(sg * met(Ar[c][i].sum(0)) for c, sg in CON["글(32B−T8)|F8"]) - sum(sg * met(Ar[c][i].sum(0)) for c, sg in CON["글(32B−T8)|LR"]) for i in IDX])
    res["상호작용"] = {"U1.5 %p": [a[0] * 100, np.quantile(bs[:, 0], .025) * 100, np.quantile(bs[:, 0], .975) * 100]}
    res["칸 값"] = {c: {"U1.5": met(Ar[c].sum(0))[0], "R1": met(Ar[c].sum(0))[1], "R2/h": met(Ar[c].sum(0))[2], "응답": int(Ar[c][:, 6].sum())} for c in Ar}
    OUT["대비"][mode] = res; print("X2CON", mode, {k: [round(x, 2) for x in v["U1.5 %p"]] for k, v in res.items() if isinstance(v, dict) and "U1.5 %p" in v}, flush=True)
os.makedirs("/o/out", exist_ok=True)
json.dump(OUT, open("/o/out/eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
with open("/o/out/per.jsonl", "w", encoding="utf-8") as fo:
    for r in PER: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("X2DONE", flush=True)
