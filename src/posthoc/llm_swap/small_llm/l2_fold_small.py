# -*- coding: utf-8 -*-
"""l2_fold_small(SMALL-LLM-PLAN v0.1 사본) — 원 l2_fold 와의 차이: LLM 점수 파일 두 개를 환경변수 L2F_SC(쉼표)로 받고, 출력 폴더를 L2F_OUT 으로 받는다.
레시피 · 평가 · 행 구성은 그대로다. 32B 판(원 점수)과 2.4B 판을 같은 사본으로 돌려 비교한다.
원 설명: l2_fold — 기존 2안(L2 · L2m) 결합 head 를 **겹별 fit 으로 재학습**한 개발 평가(71517 · 탐색).
사용(phd-vap1-snap · /work vap1 · /out online · /st = st_run · /l2 = 실시간 채점 폴더):
  python3 -I l2_fold.py repro   옛 head(l2_heads.pkl)를 다섯 겹 모두에 써서 l2_eval 의 /st/l2/eval.json 을 숫자 그대로 재현하는지(리팩터 검사)
  python3 -I l2_fold.py run     겹별 head 재학습 판 → /st/l2f/eval.json · /st/l2f/per.jsonl · /st/l2f/heads.json
점수 행(l2_eval 과 같음): L2 = [lg VAP(=X[:,0]) · lg LLM · 빈 글 표시 · X[:,2:6]] · L2m = 앞 셋 · 6특징 모두 있고 글 상태가 있는 tick 만 · 빈 글 = p 0.5.
겹별 학습 레시피(옛 `base12_offline.py` streams_l2 를 실시간 fit tick 으로 옮김 · 결과 보기 전 고정):
  학습 행 = 그 겹 **fit 성분** 조각의 참조 사건마다 1행 — 사건 시작 t0 + 0.3초 이상인 그 사건의 첫 tick(같은 사건 ri) 하나만 보고,
  그 tick 이 보류가 아니고 6특징 유한 · 글 상태 있음이면 행으로 쓴다(아니면 그 사건은 건너뜀 · 더 뒤 tick 을 찾지 않음 · 옛 규칙과 같음).
  라벨 = 차례 넘김(shift) 1 · hold 0 · StandardScaler + LogisticRegression(C=1 · max_iter 3000 · random_state 0) · 가중 없음.
  ⚠ 옛 레시피와 다른 점(새 레시피로 명시): 학습 원천이 오프라인 dev 조각 → 실시간 fit 조각 tick · 보류 tick 제외 조건 추가.
평가: l2_eval 과 같은 OnRegion · sel · 지연 m ∈ {0.35, 0.7} · λ 격자 · 기존 10평가 자기 λ* · 성분 계수(cal 과 outer 는 그 겹 head 로 채점).
이 결과로 주 후보 · 마진 · 비교 대상을 다시 고르지 않는다."""
import sys, os, json, math, pickle, hashlib, collections
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
MODE = sys.argv[1]
FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, A0, B0, G, POL, addc, ext_fail = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"], F["addc"], F["ext_fail"]; WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
SCF = os.environ["L2F_SC"].split(","); ODIR = os.environ["L2F_OUT"]
SC = {}
for p in SCF:
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in SC: raise SystemExit(f"L2FSTOP 점수 중복 {r['id']}")
        if not (math.isfinite(r["p"]) and 0 <= r["p"] <= 1): raise SystemExit(f"L2FSTOP 점수 범위 {r}")
        SC[r["id"]] = r["p"]
NEWIDS = {json.loads(l)["id"] for l in open("/st/l2/new_texts.jsonl", encoding="utf-8")}
if not NEWIDS <= set(SC): raise SystemExit("L2FSTOP 새 글 점수 누락")
lg = lambda p: float(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))))
P_ON, _, A = F["load"](); OP = {(P["src"], P["piece"]): P for P in P_ON}; TT = {}
for l in open("/st/l2/tick_text.jsonl", encoding="utf-8"):
    r = json.loads(l); TT[(r["src"], r["piece"])] = {j: row for j, row in r["p"]}
if set(TT) != set(OP): raise SystemExit("L2FSTOP 조각 목록")
# tick 별 입력 행(한 번만)
ROWS = {}  # id(S) → (idx, full(n,7), m(n,3))
for key, P in OP.items():
    for j, S in enumerate(P["sil"][POL]):
        row = TT[key][j]
        if len(row) != len(S["t"]): raise SystemExit(f"L2FSTOP tick 수 {key} {j}")
        X = S["X"]; ok = np.isfinite(X).all(1); idx, fu, mm = [], [], []
        for q in range(len(X)):
            if not ok[q] or row[q] is None: continue
            fid, emp = row[q]; pL = 0.5 if emp else SC[fid]
            base = [float(X[q, 0]), lg(pL), float(emp)]; idx.append(q); fu.append(base + [float(v) for v in X[q, 2:6]]); mm.append(base)
        ROWS[id(S)] = (np.array(idx, np.int64), np.array(fu, float).reshape(-1, 7), np.array(mm, float).reshape(-1, 3))
def train_rows(pieces):
    Xf, Xm, Y = [], [], []; skip = collections.Counter()
    for P in pieces:
        first = {}  # 사건 k → (t, S, q)
        for S in P["sil"][POL]:
            for q, (t, k) in enumerate(zip(S["t"], S["ri"])):
                if k < 0: continue
                t0 = P["refs"][k][0]
                if t >= t0 + 0.3 - 1e-9 and (k not in first or t < first[k][0]): first[k] = (t, S, q)
        for k, (t, S, q) in first.items():
            if S["held"][q]: skip["보류"] += 1; continue
            idx, fu, mm = ROWS[id(S)]; w = np.flatnonzero(idx == q)
            if len(w) == 0: skip["특징 · 글 상태 없음"] += 1; continue
            Xf.append(fu[w[0]]); Xm.append(mm[w[0]]); Y.append(int(P["refs"][k][2] != "hold"))
        skip["사건 tick 없음"] += len(P["refs"]) - len(first)
    return np.array(Xf), np.array(Xm), np.array(Y), dict(skip)
def fit_heads(Xf, Xm, Y):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    sc = StandardScaler().fit(Xf); clf = LogisticRegression(max_iter=3000, C=1, random_state=0).fit(sc.transform(Xf), Y)
    s3 = StandardScaler().fit(Xm); c3 = LogisticRegression(max_iter=3000, C=1, random_state=0).fit(s3.transform(Xm), Y)
    return {"L2": (sc, clf), "L2m": (s3, c3)}
def scorer(H, arm):
    C = {}
    def f(S):
        k_ = id(S)
        if k_ not in C:
            idx, fu, mm = ROWS[k_]; out = np.full(len(S["t"]), np.nan)
            if len(idx):
                sc, clf = H[arm]; Z = fu if arm == "L2" else mm; out[idx] = np.round(clf.predict_proba(sc.transform(Z))[:, 1], 5)
            C[k_] = out
        return C[k_]
    return f
def _auc(x, y):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); xs = x[o]; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]: j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1 = int(y.sum()); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
_xf, _xm, _y, _sk = train_rows(P_ON)                                                        # 이 사본에서 추가: 전 조각 사건 첫 tick 에서 LLM 점수 단독 AUC(shift vs hold · 빈 글 행 포함 / 제외)
_ne = _xm[:, 2] == 0
LLMAUC = {"행": int(len(_y)), "shift": int(_y.sum()), "AUC(모든 행)": _auc(_xm[:, 1], _y), "빈 글 아닌 행": int(_ne.sum()), "AUC(빈 글 제외)": _auc(_xm[_ne, 1], _y[_ne]), "건너뜀": _sk}
print("L2FAUC", LLMAUC, flush=True)
if MODE == "repro": H0 = pickle.load(open("/work/base12/l2_heads.pkl", "rb")); HK = {K: H0 for K in range(5)}; HINFO = {"head": "옛 l2_heads.pkl(ef22de7e) 다섯 겹 공통"}
elif MODE == "run":
    HK, HINFO = {}, {}
    for K in range(5):
        role = A["역할"][str(K)]; fitOn = [P for P in P_ON if role[P["comp"]] == "fit"]
        Xf, Xm, Y, sk = train_rows(fitOn)
        if len(Y) < 100 or Y.min() == Y.max(): raise SystemExit(f"L2FSTOP 겹 {K} 학습 행 부족 {len(Y)}")
        HK[K] = fit_heads(Xf, Xm, Y)
        HINFO[str(K)] = {"학습 행": int(len(Y)), "shift": int(Y.sum()), "건너뜀": sk, "fit 성분": len({P["comp"] for P in fitOn}),
                         "L2 계수": [round(float(c), 4) for c in HK[K]["L2"][1].coef_[0]], "L2m 계수": [round(float(c), 4) for c in HK[K]["L2m"][1].coef_[0]],
                         "L2 반복": int(HK[K]["L2"][1].n_iter_[0]), "L2m 반복": int(HK[K]["L2m"][1].n_iter_[0])}
        print("L2FHEAD", K, HINFO[str(K)]["학습 행"], HINFO[str(K)]["shift"], sk, flush=True)
else: raise SystemExit("모드?")
OUT = {"모드": MODE, "script": fsha(os.path.abspath(__file__)), "fdtx": fsha(FX), "점수 파일": {p: fsha(p)[:16] for p in SCF}, "tick_text": fsha("/st/l2/tick_text.jsonl")[:16], "head": HINFO, "LLM 단독 AUC": LLMAUC, "군": {}}; PER = []
for arm in ("L2", "L2m"):
    for m in (0.35, 0.7):
        der = v0p(1, m, WAIT); R = {"PER": {str(l): {} for l in G}, "self_v": {str(l): [] for l in G}}
        for K in range(5):
            f = scorer(HK[K], arm); role = A["역할"][str(K)]; cal = [P for P in P_ON if role[P["comp"]] == "cal"]; byc = collections.defaultdict(list)
            for P in P_ON:
                if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
            asg = F["split_cal"](P_ON, role); half = {h: [P for P in cal if asg[P["comp"]] == h] for h in "AB"}
            AG = OnRegion(cal, POL, f, der).aggs(); AGh = {h: OnRegion(half[h], POL, f, der).aggs() for h in "AB"}; RO = {c: OnRegion(Ps, POL, f, der) for c, Ps in byc.items()}; RH = {h: OnRegion(half[h], POL, f, der) for h in "AB"}
            for lam in G:
                b, _ = sel(AG, lam * A0, lam * B0); th = b["θ"] if b else None
                for c_, Rg in RO.items():
                    cc = Rg.count(th); R["PER"][str(lam)][c_] = cc; PER.append({"군": f"{arm} m={m}", "λ": str(lam), "겹": K, "성분": c_, **{k_: cc[k_] for k_ in ("s", "sa1.5", "h", "hi", "speech", "min", "fires")}})
                for s_, d_ in (("A", "B"), ("B", "A")):
                    bb, _ = sel(AGh[s_], lam * A0, lam * B0); R["self_v"][str(lam)].append(ext_fail(RH[d_].count(bb["θ"] if bb else None)))
        pooled = {}
        for lam in G:
            tot = {}
            for cc in R["PER"][str(lam)].values(): addc(tot, cc)
            pooled[str(lam)] = {"U1.5": tot["sa1.5"] / tot["s"], "끼어듦": tot["hi"] / tot["h"], "발화 중/h": tot["speech"] / (tot["min"] / 60), "두 상한": not ext_fail(tot), "자기 v": float(np.mean(R["self_v"][str(lam)]))}
        ok_ = [l for l in G if np.mean(R["self_v"][str(l)]) <= 0.10 + 1e-12]; ls = max(ok_) if ok_ else None
        OUT["군"][f"{arm} m={m}"] = {"pooled": pooled, "자기 λ*": ls, "λ* 의 U": pooled[str(ls)]["U1.5"] if ls is not None else None}
        print("L2FEVAL", MODE, arm, "m", m, {l: round(pooled[l]["U1.5"], 4) for l in ("1.0", "0.7", "0.4")}, "λ*", ls, flush=True)
if MODE == "repro":
    old = json.load(open("/st/l2/eval.json", encoding="utf-8"))["군"]
    same = all(abs(old[g]["pooled"][l][k] - OUT["군"][g]["pooled"][l][k]) < 1e-12 for g in old for l in old[g]["pooled"] for k in ("U1.5", "끼어듦", "발화 중/h")) and all(old[g]["자기 λ*"] == OUT["군"][g]["자기 λ*"] for g in old)
    print("L2FREPRO", "같음" if same else "다름", flush=True); sys.exit(0 if same else 2)
os.makedirs(ODIR, exist_ok=True)
json.dump(OUT, open(f"{ODIR}/eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
with open(f"{ODIR}/per.jsonl", "w", encoding="utf-8") as fo:
    for r in PER: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("L2FDONE", flush=True)
