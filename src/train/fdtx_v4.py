# -*- coding: utf-8 -*-
"""fdtx — 퍼지 기여 보강 탐색 하네스(실험 노트 방식 · 71517 만).
s32b_cv 의 오프라인 prep(학습 행) · 역할(화자 묶음 5겹) · s32bon_cv 의 실시간 onprep(sidecar 6특징 tick) 을 그대로 쓴다.
변형 하나 = (학습기 · 격자 · 열 · 학습 행 · 표본 가중 · 시간 결합 규칙). 겹마다 fit 에서 학습(격자가 둘 이상이면 화자 반분 내부 log-loss 선택)
→ cal 에서 λ 격자별 θ(cont35 · 외부 상한 × λ) → outer 화자 성분별 계수 · 자기 λ\* 탐침(cal 성분 2분할 양방향 10평가) · 크기 · 지연.
모드(phd-vap1-snap · CPU · /out = online):
  qa <arm>                 : 기준 하나 재현(F8 · F32 · B6p=GBDT · D6p=CART · H6p′ · L6p′ · G1′ 를 원 사양으로 다시 학습 → s32b/s32c cfg · s32bon λ=1 θ · 공통 예산 check(λ=0.5) OOF 계수 일치) → /out/fdtx/qa_<arm>.json
                             (기준 7개를 병렬로 돌리려고 arm 하나씩으로 나눔 · 판정 내용은 같음)
  run <spec.json> <i> <n>  : 변형 목록의 i::n 몫 → /out/fdtx/runs/<name>.pkl + /out/fdtx/runs.jsonl 한 줄(이미 있으면 건너뜀)
                             (QA 와 동시에 돌린다 · 집계는 qa_<arm>.json 7개가 모두 같은 script 해시로 통과일 때만 쓴다)
v4: v3 에 잎 재학습(refit)을 더했다 — 학습한 트리의 구조는 그대로 두고 표현 Φ(퍼지 = 잎 소속도 · CART/GBDT = 잎 지시자 원-핫)만 꺼내
  위험 겨냥 목적(가중 CE · 짝 순위 로지스틱 · 꼬리 음성 짝)으로 잎 값을 다시 맞춘다. 같은 재학습을 단단한 잎에도 똑같이 적용해 "소속도 자체의 몫"을 가른다.
  qa4 모드가 Φ 추출이 원 모형 예측을 그대로 재현하는지(퍼지 잎 확률 · CART 잎 값 · GBDT 결정 함수) 먼저 확인한다. v3 경로의 계산은 바꾸지 않았다.
v3: v2 에 ① 시간 결합 연산 확장(derive "fit:<op+op…>" · min·prod·luk·mean·ema) ② cfg_from(같은 격자·가중 없음일 때 1차 기록 cfg 재사용 = 내부 선택 결과 그대로) ③ 겹 안 점수 캐시(같은 S 재채점 생략) 를 더했다.
  qa3 모드가 E 계열 4개를 v1 기록과 숫자 그대로 재현하는지(derive "fit" 와 "fit:min" 둘 다) 먼저 확인한다. 1차 경로("fit")의 계산은 바꾸지 않았다.
v2: 3a18a370… 판에서 HardFDT 크기 측정 pickle 이 실패해(모듈 s32b_lib 없음) 모듈 등록 한 줄만 더했다. H 계열(H6p QA · G:H[L=*])은 v2 로 다시 돌리고,
  집계는 줄마다 기록된 script 해시와 같은 해시의 QA 로 짝짓는다.
"""
import sys, os, json, hashlib, collections, pickle, time
import numpy as np
MODE = sys.argv[1]; O = "/out"; OUTD = f"{O}/fdtx"; os.makedirs(f"{OUTD}/runs", exist_ok=True)
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
SELF = fsha(os.path.abspath(__file__))
LIBP = f"{O}/fx/s32bon_cv.py"
if fsha(LIBP) != "b568bcaf785a53fa008994bbd9e819b4ac68bed1ff5c6644122a6ff023102518": raise SystemExit("FDTXSTOP s32bon")
_argv = sys.argv; sys.argv = ["s32bon_cv.py", "__lib__"]; Lo = {"__name__": "s32bon_lib", "__file__": LIBP}
try: exec(compile(open(LIBP, encoding="utf-8").read(), LIBP, "exec"), Lo)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _argv
Lb = Lo["L"]; import __main__; __main__.HardFDT = Lb["HardFDT"]
import types as _ty; _m = _ty.ModuleType("s32b_lib"); _m.HardFDT = Lb["HardFDT"]; sys.modules.setdefault("s32b_lib", _m)  # HardFDT 직렬화(크기 측정)용 모듈 등록 · 계산 경로 변화 없음
A0, B0 = Lo["A0"], Lo["B0"]; OnRegion, sel, KEYS, addc, v0p_derived, WAIT = Lo["OnRegion"], Lo["sel"], Lo["KEYS"], Lo["addc"], Lo["v0p_derived"], Lo["WAIT"]
pol_rows, ref_rows, p1, fit_lr, log_loss = Lb["pol_rows"], Lb["ref_rows"], Lb["p1"], Lb["fit_lr"], Lb["log_loss"]
from fuzzydtree import FuzzyTreeClassifier  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier  # noqa: E402
G = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4); POL = "cont35"; RS = 20261103
SON = f"{O}/s32bon"; ONP = "40241eb477eafc10706bed0e020c78da8fd7e1920485842dbd648d252e85029d"
# ══ 자료 ══
def load():
    if fsha(f"{SON}/onprep.pkl") != ONP: raise SystemExit("FDTXSTOP onprep")
    P_ON = pickle.load(open(f"{SON}/onprep.pkl", "rb")); D = pickle.load(open(f"{O}/s32b/prep.pkl", "rb")); P_OFF, A = D["P"], D["A"]
    pc = {(x["src"], x["piece"]): x["comp"] for x in P_OFF}
    for P in P_ON: P["comp"] = pc[(P["src"], P["piece"])]
    return P_ON, P_OFF, A
def rows_of(P, which):
    """(j, y, w, 종류) · 종류 = shift(y=1) / hold / speech."""
    if which == "ref": return [(j, y, w, "shift" if y == 1 else "hold") for j, y, w in ref_rows(P)]
    rr, _ = pol_rows(P); return [(j, y, w, "shift" if y == 1 else ("speech" if P["sp"][j] else "hold")) for j, y, w in rr]
def stack(pieces, cols, which):
    X, y, w, g, ty = [], [], [], [], []
    for P in pieces:
        for j, yy, ww, tt in rows_of(P, which): X.append(P["X"][j][cols]); y.append(yy); w.append(ww); g.append(P["comp"]); ty.append(tt)
    return np.array(X, float), np.array(y, int), np.array(w, float), np.array(g, object), np.array(ty, object)
# ══ 학습기 ══
def build(kind, p):
    p = dict(p); kw = p.pop("kw", {})
    if kind == "fdt": return FuzzyTreeClassifier(include_hard_splits=False, max_depth=p.get("depth", 6), min_samples_leaf=p.get("msl", 20), random_state=RS, margin_min_scale=p["mms"], max_leaves=p["L"], **kw)
    if kind == "hfdt": return Lb["HardFDT"](include_hard_splits=False, max_depth=p.get("depth", 6), min_samples_leaf=p.get("msl", 20), random_state=RS, margin_min_scale=p.get("mms", 0.4), max_leaves=p["L"], **kw)
    if kind == "cart": return DecisionTreeClassifier(criterion=p.get("crit", "gini"), max_depth=p.get("depth", 6), min_samples_leaf=p.get("msl", 20), random_state=RS, max_leaf_nodes=p["L"])
    if kind == "gbdt": return GradientBoostingClassifier(loss="log_loss", learning_rate=p.get("lr", 0.05), subsample=p.get("ss", 1.0), min_samples_leaf=p.get("msl", 20), max_features=None, n_iter_no_change=None, random_state=RS,
                                                         max_depth=p.get("d", 3), n_estimators=p["n"], max_leaf_nodes=p.get("mln"))
    if kind == "hgb": return HistGradientBoostingClassifier(learning_rate=p.get("lr", 0.05), max_iter=p["n"], max_leaf_nodes=p.get("mln", 31), max_depth=p.get("d"), min_samples_leaf=p.get("msl", 20), l2_regularization=p.get("l2", 0.0), early_stopping=False, random_state=RS)
    if kind == "ffor":
        from fuzzydtree import FuzzyForestClassifier
        return FuzzyForestClassifier(n_estimators=p["n"], max_features=p.get("mf", None), bootstrap=True, max_samples=p.get("ms"), random_state=RS, include_hard_splits=False, max_depth=p.get("depth", 6), min_samples_leaf=p.get("msl", 20), margin_min_scale=p["mms"], max_leaves=p["L"], **kw)
    if kind == "fgb":
        from fuzzydtree import FuzzyGradientBoostingClassifier
        return FuzzyGradientBoostingClassifier(n_estimators=p["n"], learning_rate=p.get("lr", 0.1), subsample=p.get("ss", 1.0), max_depth=p.get("depth", 3), random_state=RS, include_hard_splits=False, min_samples_leaf=p.get("msl", 20), margin_min_scale=p["mms"], max_leaves=p.get("L"), **kw)
    raise ValueError(kind)
def fit_one(kind, p, X, y, w):
    if kind == "lr": return ("lr", fit_lr(X, y, w))
    return ("sk", build(kind, p).fit(X, y, sample_weight=w))
def prob(M, X):
    t, m = M
    if t == "lr": sc, lr = m; return p1(lr, sc.transform(X))
    return p1(m, X)
def reweight(w, y, ty, X, spec, kind, p):
    """표본 가중 계열 C. spec = None | {"hold": γh, "speech": γs} | {"tail": γ, "q": 분위, 위 둘 선택}."""
    if not spec: return w
    w = w.copy()
    if "hold" in spec: w[ty == "hold"] *= spec["hold"]
    if "speech" in spec: w[ty == "speech"] *= spec["speech"]
    if "tail" in spec:  # 두 단계: 1차 학습 점수 상위 분위 이상의 음성 사례 가중
        z = prob(fit_one(kind, p, X, y, w), X); thr = np.quantile(z, spec.get("q", 0.8)); w[(y == 0) & (z >= thr)] *= spec["tail"]
    return w
def inner(kind, grid, X, y, w, wl, g):
    """화자 반분(s32b_cv inner_choose 와 같은 순열) · 학습 가중 w · 평가 가중 wl(원 가중) · log-loss 최소."""
    if len(grid) == 1: return grid[0], None
    cs = sorted(set(g.tolist())); r2 = np.random.default_rng(RS); pm = [cs[i] for i in r2.permutation(len(cs))]
    half = [set(pm[: len(pm) // 2]), set(pm[len(pm) // 2:])]; sc = []
    for p in grid:
        ll = []
        for hs in half:
            te = np.array([x in hs for x in g]); tr = ~te
            ll.append(log_loss(y[te], prob(fit_one(kind, p, X[tr], y[tr], w[tr]), X[te]), labels=[0, 1], sample_weight=wl[te]))
        sc.append(float(np.mean(ll)))
    k = int(np.argmin(sc)); return grid[k], [round(v, 6) for v in sc]
def scorer(M, cols):
    def f(S):
        X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan)
        if ok.any(): out[ok] = np.round(prob(M, X[ok][:, cols]).astype(float), 5)
        return out
    return f
def size_of(M, X1):
    t, m = M; r = {"직렬화 바이트": len(pickle.dumps(m, protocol=4))}
    if t == "lr": r["파라미터"] = int(m[1].coef_.size + m[1].intercept_.size + 2 * m[0].mean_.size); return r
    if isinstance(m, FuzzyTreeClassifier):
        try: r["리프"] = int(len(m._collect_all_leaf_weights(X1[:1])[0]))
        except Exception: pass
    if isinstance(m, DecisionTreeClassifier): r["리프"] = int(m.get_n_leaves())
    if isinstance(m, GradientBoostingClassifier): r["리프"] = int(sum(e.tree_.n_leaves for e in m.estimators_.ravel())); r["나무"] = int(m.estimators_.size)
    if hasattr(m, "estimators_") and not isinstance(m, GradientBoostingClassifier):
        try:
            r["나무"] = len(m.estimators_); r["리프"] = int(sum(len(e._collect_all_leaf_weights(X1[:1])[0]) for e in m.estimators_))
        except Exception: pass
    return r
def latency_us(M, X1, n=400):
    x = X1[:1]; ts = []
    for _ in range(n):
        a = time.perf_counter_ns(); prob(M, x); ts.append((time.perf_counter_ns() - a) / 1e3)
    return float(np.median(ts))
KM = [(k, m) for k in (1, 2, 3) for m in (0.0, 0.35, 0.7)]
M3 = (0.0, 0.35, 0.7)
OPG = {"min": [("min", k, m) for k in (1, 2, 3) for m in M3], "prod": [("prod", k, m) for k in (2, 3) for m in M3], "luk": [("luk", k, m) for k in (2, 3) for m in M3],
       "mean": [("mean", k, m) for k in (2, 3) for m in M3], "ema": [("ema", a, m) for a in (0.3, 0.5, 0.7) for m in M3]}
def derived_op(op, p, m, wait):
    """v3 · v0p_derived 와 같은 창 규칙(시작 지연 max(wait, m) · NaN 은 창 비움) 위에서 결합 연산만 바꾼다.
    min = 최근 k 개 최솟값(괴델 t-norm · v0p_derived 와 같음) · prod = 곱 t-norm · luk = Łukasiewicz max(0, Σ−(k−1)) · mean = 산술 평균 · ema = 지수 평활(p=α · 창 시작부터)."""
    st = max(wait, m)
    def f(tt, e, v):
        out = np.full(len(v), np.nan); run = []; z = None
        for i in range(len(v)):
            if tt[i] < e + st - 1e-9: continue
            if np.isnan(v[i]): run = []; z = None; continue
            if op == "ema": z = v[i] if z is None else p * v[i] + (1 - p) * z; out[i] = z; continue
            run.append(v[i]); run = run[-p:]
            if len(run) == p:
                if op == "min": out[i] = min(run)
                elif op == "prod": out[i] = float(np.prod(run))
                elif op == "luk": out[i] = max(0.0, float(sum(run)) - (p - 1))
                elif op == "mean": out[i] = float(sum(run)) / p
                else: raise ValueError(op)
        return out
    return f
def make_der(rule):
    if not rule: return None
    if len(rule) == 2: return v0p_derived(rule[0], rule[1], WAIT[POL])
    return derived_op(rule[0], rule[1], rule[2], WAIT[POL])
def choose_rule_ops(fitOn, f, ops):
    best = None
    for op in ops:
        for (o_, p_, m_) in OPG[op]:
            b, _ = sel(OnRegion(fitOn, POL, f, derived_op(o_, p_, m_, WAIT[POL])).aggs(), A0, B0); U = b["U"] if b else -1
            if best is None or U > best[3] + 1e-15: best = (o_, p_, m_, U)
    return [best[0], best[1], best[2]]
def cached(f):
    C = {}
    def g(S):
        k_ = id(S)
        if k_ not in C: C[k_] = f(S)
        return C[k_]
    return g
CFGF = {}
from sklearn.linear_model import LogisticRegression  # noqa: E402
import scipy.sparse as _sp  # noqa: E402
def phi_of(M, X):
    """학습한 트리의 표현: 퍼지 = 잎 소속도(행 합 1) · CART = 잎 원-핫 · GBDT = 나무별 잎 원-핫(희소)."""
    t, m = M
    if isinstance(m, FuzzyTreeClassifier): return m._collect_all_leaf_weights(m._encode_predict(X))[1]
    if isinstance(m, DecisionTreeClassifier):
        ids = m.apply(X); leaves = np.flatnonzero(m.tree_.children_left == -1); pos = {v: i for i, v in enumerate(leaves)}
        return _sp.csr_matrix((np.ones(len(ids)), (np.arange(len(ids)), [pos[v] for v in ids])), shape=(len(ids), len(leaves)))
    if isinstance(m, GradientBoostingClassifier):
        A_ = m.apply(X).reshape(len(X), -1); blocks = []
        for j, e in enumerate(m.estimators_.ravel()):
            leaves = np.flatnonzero(e.tree_.children_left == -1); pos = np.full(e.tree_.node_count, -1); pos[leaves] = np.arange(len(leaves))
            blocks.append(_sp.csr_matrix((np.ones(len(X)), (np.arange(len(X)), pos[A_[:, j].astype(int)])), shape=(len(X), len(leaves))))
        return _sp.hstack(blocks).tocsr()
    raise ValueError(type(m))
class Refit:
    """잎 재학습 모형: s = a·(Φz) + b → 확률 σ(s). a·b 는 fit 행 점수의 중앙 0 · 표준편차 2 로 맞추는 단조 변환(순위 불변 · 5자리 반올림 해상도 보호)."""
    classes_ = np.array([0, 1])
    def __init__(self, M, z, a, b, xs=None): self.M, self.z, self.a, self.b, self.xs = M, z, a, b, xs
    def raw(self, X):
        F_ = phi_of(self.M, X)
        if self.xs is not None: F_ = (_sp.hstack([F_, _sp.csr_matrix(self.xs.transform(X))]).tocsr() if _sp.issparse(F_) else np.hstack([F_, self.xs.transform(X)]))
        return np.asarray(F_ @ self.z).ravel()
    def predict_proba(self, X):
        q = 1.0 / (1.0 + np.exp(-(self.a * self.raw(X) + self.b))); return np.c_[1 - q, q]
def refit(M, X, y, w, ty, R_):
    """R_ = {"obj": "ce" | "pair" | "pairT", "h": γ_hold, "s": γ_speech, "C": L2 역수, "x": 원 특징도 붙임(bool), "n": 짝 수}."""
    F_ = phi_of(M, X); xs = None
    if R_.get("x"):
        from sklearn.preprocessing import StandardScaler
        xs = StandardScaler().fit(X); F_ = (_sp.hstack([F_, _sp.csr_matrix(xs.transform(X))]).tocsr() if _sp.issparse(F_) else np.hstack([F_, xs.transform(X)]))
    gam = np.where(ty == "speech", R_.get("s", 1.0), np.where(ty == "hold", R_.get("h", 1.0), 1.0)); C_ = R_.get("C", 1.0)
    if R_["obj"] == "ce":
        lr = LogisticRegression(C=C_, max_iter=3000).fit(F_, y, sample_weight=w * gam); z = lr.coef_.ravel()
    else:
        rng = np.random.default_rng(RS); pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
        if R_["obj"] == "pairT":  # 꼬리 음성: 원 모형 점수가 양성 점수 중앙값 이상인 음성만
            z0 = prob(M, X); neg = neg[z0[neg] >= np.median(z0[pos])]
        n_ = R_.get("n", 40000); wp = w[pos] / w[pos].sum(); wn = (w[neg] * gam[neg]) / (w[neg] * gam[neg]).sum()
        ip = rng.choice(pos, n_, p=wp); iN = rng.choice(neg, n_, p=wn); D = F_[ip] - F_[iN]
        DD = _sp.vstack([D, -D]).tocsr() if _sp.issparse(D) else np.vstack([D, -D])
        lr = LogisticRegression(C=C_, max_iter=3000, fit_intercept=False).fit(DD, np.r_[np.ones(n_), np.zeros(n_)]); z = lr.coef_.ravel()
    sraw = np.asarray(F_ @ z).ravel(); sd = float(np.std(sraw)); a = 2.0 / sd if sd > 1e-12 else 1.0; b = -a * float(np.median(sraw))
    return ("sk", Refit(M, z, a, b, xs))
def cfg_from(name, k):
    if name not in CFGF: CFGF[name] = pickle.load(open(f"{OUTD}/runs/{name.replace(':', '_').replace('/', '_')}.pkl", "rb"))
    return CFGF[name]
def choose_rule(fitOn, f):
    best = None
    for kk, mm in KM:
        b, _ = sel(OnRegion(fitOn, POL, f, v0p_derived(kk, mm, WAIT[POL])).aggs(), A0, B0); U = b["U"] if b else -1
        if best is None or U > best[2] + 1e-15: best = (kk, mm, U)
    return [best[0], best[1]]
def split_cal(P_ON, role):  # 운영점 예산 점검의 split_cal 과 같은 결정적 탐욕 2분할
    comps = sorted({P["comp"] for P in P_ON if role[P["comp"]] == "cal"}); SRCS = ("cal", "holdout2")
    h = {c: {s: 0.0 for s in SRCS} for c in comps}
    for P in P_ON:
        if P["comp"] in h: h[P["comp"]][P["src"]] += P["min"] / 60
    T = {s: sum(h[c][s] for c in comps) for s in SRCS}; B = [{s: 0.0 for s in SRCS} for _ in (0, 1)]; out = {}
    for c in sorted(comps, key=lambda c: (-sum(h[c].values()), c)):
        def score(b): return sum((B[b][s] + h[c][s]) / (0.5 * T[s]) for s in SRCS if T[s] > 0 and h[c][s] > 0)
        bb = min((0, 1), key=lambda b: (score(b), sum(B[b].values()), b)); out[c] = "AB"[bb]
        for s in SRCS: B[bb][s] += h[c][s]
    return out
def ext_fail(c): return bool(c["hi"] / c["h"] > A0 + 1e-12 or c["speech"] / (c["min"] / 60) > B0 + 1e-9)
def run_variant(V, P_ON, P_OFF, A, keep_models=False):
    t0 = time.time(); kind, grid, cols, which = V["kind"], V["grid"], V.get("cols", list(range(6))), V.get("rows", "pol")
    R = {"name": V["name"], "fam": V.get("fam"), "spec": V, "겹": {}, "PER": {lam: {} for lam in G}, "self_v": {lam: [] for lam in G}}; models = {}
    for k in range(5):
        role = A["역할"][str(k)]; tk = time.time()
        fitOff = [P for P in P_OFF if role.get(P["comp"]) == "fit"]; X, y, w, g, ty = stack(fitOff, cols, which)
        wt = reweight(w, y, ty, X, V.get("weight"), kind, grid[0])
        if V.get("cfg_from"):
            R_src = cfg_from(V["cfg_from"], k); assert R_src["spec"]["grid"] == grid and R_src["spec"]["kind"] == kind and not V.get("weight") and not R_src["spec"].get("weight") and R_src["spec"].get("rows", "pol") == which, "cfg_from 조건"
            p, ll = R_src["겹"][str(k)]["cfg"], "cfg_from:" + V["cfg_from"]
        else: p, ll = inner(kind, grid, X, y, wt, w, g)
        M = fit_one(kind, p, X, y, wt)
        if V.get("refit"): M = refit(M, X, y, w, ty, V["refit"])
        f = cached(scorer(M, cols))
        fitOn = [P for P in P_ON if role[P["comp"]] == "fit"]; calOn = [P for P in P_ON if role[P["comp"]] == "cal"]
        der_spec = V.get("derive")
        if der_spec == "fit": rule = choose_rule(fitOn, f)
        elif isinstance(der_spec, str) and der_spec.startswith("fit:"): rule = choose_rule_ops(fitOn, f, der_spec[4:].split("+"))
        else: rule = der_spec
        der = make_der(rule)
        AG = OnRegion(calOn, POL, f, der).aggs(); byc = collections.defaultdict(list)
        for P in P_ON:
            if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
        RO = {c_: OnRegion(Ps, POL, f, der) for c_, Ps in byc.items()}; ths = {}
        for lam in G:
            b, nok = sel(AG, lam * A0, lam * B0); th = b["θ"] if b else None; ths[lam] = th
            for c_, Rg in RO.items(): R["PER"][lam][c_] = Rg.count(th)
        asg = split_cal(P_ON, role); half = {hh: [P for P in calOn if asg[P["comp"]] == hh] for hh in "AB"}
        for s_, d_ in (("A", "B"), ("B", "A")):
            AGs = OnRegion(half[s_], POL, f, der).aggs(); RD = OnRegion(half[d_], POL, f, der)
            for lam in G:
                b, _ = sel(AGs, lam * A0, lam * B0); R["self_v"][lam].append(ext_fail(RD.count(b["θ"] if b else None)))
        R["겹"][str(k)] = {"cfg": p, "inner": ll, "규칙": rule, "θ": {str(l): ths[l] for l in G}, "크기": size_of(M, X), "지연 µs": latency_us(M, X), "초": round(time.time() - tk, 1), "행": int(len(y))}
        if keep_models: models[k] = M
    pooled = {}
    for lam in G:
        tot = {}
        for cc in R["PER"][lam].values(): addc(tot, cc)
        Th = tot["min"] / 60; pooled[str(lam)] = {"U1.5": tot["sa1.5"] / tot["s"], "hold": tot["hi"] / tot["h"], "speech/h": tot["speech"] / Th, "응답": tot["fires"], "발화 중": tot["speech"], "두 상한 통과": not ext_fail(tot),
                                                  "자기 v(λ)": float(np.mean(R["self_v"][lam]))}
    ok = [lam for lam in G if np.mean(R["self_v"][lam]) <= 0.10 + 1e-12]
    R["pooled"] = pooled; R["자기 λ*"] = max(ok) if ok else None; R["초"] = round(time.time() - t0)
    return R, models
def summary_line(R):
    sz = [R["겹"][str(k)]["크기"] for k in range(5)]
    return {"name": R["name"], "fam": R["fam"], "U1.5@λ": {l: round(R["pooled"][l]["U1.5"], 5) for l in R["pooled"]}, "통과@λ": {l: R["pooled"][l]["두 상한 통과"] for l in R["pooled"]},
            "발화 중@0.5": R["pooled"]["0.5"]["발화 중"], "hold@0.5": round(R["pooled"]["0.5"]["hold"], 5), "자기 λ*": R["자기 λ*"], "자기 v@λ": {l: R["pooled"][l]["자기 v(λ)"] for l in R["pooled"]},
            "리프(겹 평균)": float(np.mean([s.get("리프", np.nan) for s in sz])), "바이트(겹 평균)": float(np.mean([s["직렬화 바이트"] for s in sz])), "지연 µs(중앙)": float(np.median([R["겹"][str(k)]["지연 µs"] for k in range(5)])),
            "cfg": [R["겹"][str(k)]["cfg"] for k in range(5)], "규칙": [R["겹"][str(k)]["규칙"] for k in range(5)], "초": R["초"], "script": SELF}

BASE = {  # 원 사양(s32b make · s32c F[L=8])
    "F8": {"name": "base:F8", "fam": "기준", "kind": "fdt", "grid": [{"mms": 0.4, "L": 8}, {"mms": 1.0, "L": 8}]},
    "F32": {"name": "base:F32", "fam": "기준", "kind": "fdt", "grid": [{"mms": m, "L": L_} for L_ in (8, 16, 32) for m in (0.4, 1.0)]},
    "B6p": {"name": "base:GBDT", "fam": "기준", "kind": "gbdt", "grid": [{"d": d, "n": n} for d in (2, 3) for n in (100, 300)]},
    "D6p": {"name": "base:CART", "fam": "기준", "kind": "cart", "grid": [{"L": L_} for L_ in (8, 16, 32)]},
    "H6p": {"name": "base:H6p", "fam": "기준", "kind": "hfdt", "grid": [{"L": L_} for L_ in (8, 16, 32)]},
    "L6p": {"name": "base:L6p", "fam": "기준", "kind": "lr", "grid": [{}]},
    "G1": {"name": "base:G1", "fam": "기준", "kind": "lr", "grid": [{}], "rows": "ref"},
}
if MODE == "qa":
    t0 = time.time(); P_ON, P_OFF, A = load(); FB, FC, A2, H0 = Lo["load_models"](); fz = json.load(open(f"{SON}/freeze.json")); FO = {k: json.load(open(f"{SON}/fold_{k}.json", encoding="utf-8")) for k in range(5)}
    CK = json.load(open(f"{O}/s3b/check.json", encoding="utf-8")); q = {"검사": {}, "실패": []}; ARM = sys.argv[2]; assert ARM in BASE
    for arm, V in ((ARM, BASE[ARM]),):
        R, models = run_variant(V, P_ON, P_OFF, A, keep_models=True); rec = {"cfg 일치": [], "θ(λ=1) 일치": [], "점수 일치(cal tick)": []}
        for k in range(5):
            if arm == "F8": refcfg = list(FC[k]["info"]["F[L=8]"]["cfg"]); got = [R["겹"][str(k)]["cfg"]["mms"], R["겹"][str(k)]["cfg"]["L"]]
            elif arm in ("L6p", "G1"): refcfg = got = None
            else:
                refcfg = list(FB[k]["info"][arm]["cfg"]) if isinstance(FB[k]["info"][arm]["cfg"], (list, tuple)) else [FB[k]["info"][arm]["cfg"]]; c = R["겹"][str(k)]["cfg"]
                got = [c["mms"], c["L"]] if arm == "F32" else ([c["d"], c["n"]] if arm == "B6p" else [c["L"]])
            rec["cfg 일치"].append(refcfg == got)
            ref_th = FO[k]["θ"][f"{arm}|cont35"]["θ"]; rec["θ(λ=1) 일치"].append(R["겹"][str(k)]["θ"]["1.0"] == ref_th)
            role = A["역할"][str(k)]; calOn = [P for P in P_ON if role[P["comp"]] == "cal"]; kind_, Mref = Lo["arms_for"](k, FB, FC)[arm]
            fr = Lo["model_fn"](kind_, Mref); fn = scorer(models[k], V.get("cols", list(range(6)))); mis = 0
            for P in calOn[:60]:
                for S in P["sil"][POL]: a_, b_ = fr(S), fn(S); mis += int(np.sum(~((np.isnan(a_) & np.isnan(b_)) | (a_ == b_))))
            rec["점수 일치(cal tick)"].append(mis == 0)
        ck = CK["합친 OOF"][f"{arm}|cont35"]["raw"]; tot = {}
        for cc in R["PER"][0.5].values(): addc(tot, cc)
        rec["check λ=0.5 OOF 계수 일치"] = all(int(tot[k_]) == int(ck[k_]) for k_ in ck if k_ != "min")
        rec["U1.5@0.5"] = R["pooled"]["0.5"]["U1.5"]; rec["초"] = R["초"]
        ok = all(rec["cfg 일치"]) and all(rec["θ(λ=1) 일치"]) and all(rec["점수 일치(cal tick)"]) and rec["check λ=0.5 OOF 계수 일치"]
        rec["통과"] = ok; q["검사"][arm] = rec
        if not ok: q["실패"].append(arm)
        pickle.dump(R, open(f"{OUTD}/runs/{V['name'].replace(':', '_')}.pkl", "wb"), protocol=4)
        with open(f"{OUTD}/runs.jsonl", "a", encoding="utf-8") as fo: fo.write(json.dumps(summary_line(R), ensure_ascii=False, default=str) + "\n")
        print("FDTXQA", arm, "통과" if ok else "실패", round(rec["U1.5@0.5"], 5), rec["초"], flush=True)
    q["통과"] = not q["실패"]; q["script"] = SELF; q["초"] = round(time.time() - t0)
    json.dump(q, open(f"{OUTD}/qa_{ARM}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str); print("FDTXQADONE", ARM, "통과" if q["통과"] else f"실패 {q['실패']}"); sys.exit(0 if q["통과"] else 3)

if MODE == "qa3":  # v3 경로(cfg_from · 캐시 · fit:min)가 1차(v1) E 계열 기록을 숫자 그대로 재현하는가
    t0 = time.time(); P_ON, P_OFF, A = load(); WHO = sys.argv[2]; SRC = {"F8": "base:F8", "GBDT": "base:GBDT", "L6p": "base:L6p", "G1": "base:G1"}; q = {"검사": {}, "실패": []}
    ref = pickle.load(open(f"{OUTD}/runs/E_{WHO}+rule.pkl", "rb")); Vb = dict(ref["spec"])
    for tag in ("fit", "fit:min"):
        V = dict(Vb, name=f"qa3:{WHO}:{tag}", derive=tag, cfg_from=SRC[WHO]); R, _ = run_variant(V, P_ON, P_OFF, A)
        rec = {"θ 일치": [R["겹"][str(k)]["θ"] == ref["겹"][str(k)]["θ"] for k in range(5)], "cfg 일치": [R["겹"][str(k)]["cfg"] == ref["겹"][str(k)]["cfg"] for k in range(5)],
               "규칙 일치": [list(R["겹"][str(k)]["규칙"])[-2:] == list(ref["겹"][str(k)]["규칙"]) and (tag == "fit" or R["겹"][str(k)]["규칙"][0] == "min") for k in range(5)],
               "PER 일치": R["PER"] == ref["PER"], "λ* 일치": R["자기 λ*"] == ref["자기 λ*"], "초": R["초"], "원 초": ref["초"]}
        ok = all(rec["θ 일치"]) and all(rec["cfg 일치"]) and all(rec["규칙 일치"]) and rec["PER 일치"] and rec["λ* 일치"]; rec["통과"] = ok; q["검사"][tag] = rec
        if not ok: q["실패"].append(tag)
        print("FDTXQA3", WHO, tag, "통과" if ok else "실패", R["초"], ref["초"], flush=True)
    q["통과"] = not q["실패"]; q["script"] = SELF; q["초"] = round(time.time() - t0)
    json.dump(q, open(f"{OUTD}/qa3_{WHO}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str); print("FDTXQA3DONE", WHO, "통과" if q["통과"] else f"실패 {q['실패']}"); sys.exit(0 if q["통과"] else 3)

if MODE == "qa4":  # Φ 추출이 원 모형을 그대로 재현하는가(겹 0 · fit 행 앞 5,000)
    P_ON, P_OFF, A = load(); role = A["역할"]["0"]; q = {"검사": {}, "실패": []}
    for nm, src in (("fdt", "base:F8"), ("cart", "base:CART"), ("gbdt", "base:GBDT")):
        R_src = cfg_from(src, 0); Vs = R_src["spec"]; cols = Vs.get("cols", list(range(6)))
        X, y, w, g, ty = stack([P for P in P_OFF if role.get(P["comp"]) == "fit"], cols, Vs.get("rows", "pol")); M = fit_one(Vs["kind"], R_src["겹"]["0"]["cfg"], X, y, w); m = M[1]
        Xs = X[:5000]; F_ = phi_of(M, Xs)
        if nm == "fdt":
            pr = np.asarray(F_ @ m.leaf_probs_); pr = pr / pr.sum(1, keepdims=True); err = float(np.max(np.abs(pr[:, 1] - m.predict_proba(Xs)[:, 1])))
        elif nm == "cart":
            leaves = np.flatnonzero(m.tree_.children_left == -1); v = m.tree_.value[leaves][:, 0, :]; v = v / v.sum(1, keepdims=True)
            err = float(np.max(np.abs(np.asarray(F_ @ v[:, 1]).ravel() - m.predict_proba(Xs)[:, 1])))
        else:
            vals = np.concatenate([e.tree_.value[np.flatnonzero(e.tree_.children_left == -1)][:, 0, 0] for e in m.estimators_.ravel()]) * m.learning_rate
            init = m.decision_function(Xs[:1])[0] - float(np.asarray(F_[:1] @ vals).ravel()[0]); err = float(np.max(np.abs(np.asarray(F_ @ vals).ravel() + init - m.decision_function(Xs))))
        ok = err < 1e-9; q["검사"][nm] = {"최대차": err, "통과": ok, "차원": int(F_.shape[1])}
        if not ok: q["실패"].append(nm)
        print("FDTXQA4", nm, ok, err, F_.shape, flush=True)
    q["통과"] = not q["실패"]; q["script"] = SELF; json.dump(q, open(f"{OUTD}/qa4.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("FDTXQA4DONE", "통과" if q["통과"] else f"실패 {q['실패']}"); sys.exit(0 if q["통과"] else 3)

if MODE == "run":
    spec, i, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); VS = json.load(open(spec, encoding="utf-8"))[i::n]
    P_ON, P_OFF, A = load()
    for V in VS:
        out = f"{OUTD}/runs/{V['name'].replace(':', '_').replace('/', '_')}.pkl"
        if os.path.exists(out): continue
        try: R, _ = run_variant(V, P_ON, P_OFF, A)
        except Exception as ex:
            with open(f"{OUTD}/runs.jsonl", "a", encoding="utf-8") as fo: fo.write(json.dumps({"name": V["name"], "fam": V.get("fam"), "실패": repr(ex)[:400], "spec": V}, ensure_ascii=False) + "\n")
            print("FDTXFAIL", V["name"], repr(ex)[:200], flush=True); continue
        pickle.dump(R, open(out, "wb"), protocol=4)
        with open(f"{OUTD}/runs.jsonl", "a", encoding="utf-8") as fo: fo.write(json.dumps(summary_line(R), ensure_ascii=False, default=str) + "\n")
        print("FDTXRUN", V["name"], round(R["pooled"]["0.5"]["U1.5"], 5), R["초"], flush=True)
    print("FDTXRUNDONE", i); sys.exit(0)
raise SystemExit("모드?")
