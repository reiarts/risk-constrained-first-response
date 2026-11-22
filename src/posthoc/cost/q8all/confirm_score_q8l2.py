# -*- coding: utf-8 -*-
"""confirm_score_q8l2(개발 사본 · 원 confirm_score 와의 차이 = l2_rows 가 경량판 onprep 무음에도 ROWS 를 만든다는 한 곳) — 확인 실행기 단계 10: 동결 정책(policies.json)을 새 자료 onprep 에 그대로 적용해 성분별 계수표 confirm_counts.json 을 낸다.
점수 함수는 최종 cal 스크립트와 같은 식을 옮겼다(결과를 보고 바꾸지 않음):
  model(F8 · F16 · G · 서비스판) = pkl {model, cols, rule} → fdtx_v4.scorer · 시간 규칙 make_der(rule)(final_train L93) · rule 은 등록표 [1, m] 과 같아야 함
  v0(B · VAP m 0.35 · 서비스 B) = 6특징 모두 유한일 때 round(σ(X[:,0]), 5) · v0p_derived(1, m, WAIT)(final_train L84-86)
  t8 = T8_lr.pkl · scorer(M, [1]) · v0p(1, m)(final_aux) · fix = 상수 1 · v0p(1, d) · θ 0.5(final_aux fix_policy · 원형 d = 1.0)
  st_mixed · st_user = 점수 파일 + ticks.jsonl 무늬 대조(final_aux load_st 그대로) · v0p(1, m)
  l2 = l2_fold.py 의 ROWS · scorer(H, arm)(글 id → LLM p · 빈 글 0.5 · 6특징 유한 · 글 상태 있는 tick 만) · v0p(1, m)
  q8 판(F@q8) = 같은 F8 · 같은 θ 를 경량판 onprep 에 적용.
계수: 성분마다 OnRegion(그 성분 조각, cont35, f, der).count(θ) · 9칸(s · sa1.0 · sa1.5 · sa2.0 · h · hi · speech · min · fires).
검사(하나라도 어긋나면 멈춤): pkl sha = 등록표 · 모든 조각에 성분 · 성분별 합 = 전체 계수(가법성) · 정책 간 성분별 분모(s · h · min) 같음 ·
  계수 제약(sa1.5 ≤ s · hi ≤ h · speech ≤ fires · 음수 · 비유한) · 계산하지 못한 정책은 "미계산" 으로 기록(조용히 빼지 않음).
사용(phd-vap1-snap · CPU · /out 읽기):
  python3 -I confirm_score.py <policies.json> <모형 폴더> <fdtx_v4.py> <onprep pkl> <onprep q8 pkl | -> <성분 표(inventory json · [{component, file}])>
                              <ST 폴더 | -> <L2 대응표 폴더,새 글 점수 jsonl | -> <합본 scores_all.jsonl | -> <자료 이름> <출력 confirm_counts.json>
  자료 이름이 "dev-" 로 시작하면(71517 리허설) 점수 · 대응표 파일의 onprep 밖 조각(같은 파일에 든 holdout2 몫)을 거른다 — 확인 자료에서는 여분이 있으면 멈춘다."""
import sys, os, json, math, glob, pickle, hashlib, collections, time
import numpy as np
K9 = ("s", "sa1.0", "sa1.5", "sa2.0", "h", "hi", "speech", "min", "fires")
FDTX_SHA = "d2517fcc8b03d897204cfb9612bcc1877d54833693098a654320a29fe2edf652"
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("SCORESTOP", m, flush=True); sys.exit(2)
POLF, MD, FX, ONP, ONQ, INV, STD, L2D, B12, DSET, OUT = sys.argv[1:12]
if os.path.exists(OUT): stop(f"이미 있음 {OUT}")
if fsha(FX) != FDTX_SHA: stop("fdtx_v4 해시")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL, v0p, WAIT = F["OnRegion"], F["POL"], F["v0p_derived"], F["WAIT"][F["POL"]]
t0 = time.time(); REG = json.load(open(POLF, encoding="utf-8"))
if REG.get("schema") != "r1-confirm-policies-1": stop("등록표 schema")
inv = json.load(open(INV, encoding="utf-8")); CM = {}
for r in inv:
    if r["file"] in CM: stop(f"성분 표 중복 {r['file']}")
    CM[r["file"]] = r["component"]
def load_on(p):
    X = pickle.load(open(p, "rb")); P = X[0] if isinstance(X, tuple) else X
    for Q in P:
        if Q["piece"] not in CM: stop(f"성분 없는 조각 {Q['piece']}")
        Q["comp"] = CM[Q["piece"]]
    if {Q["piece"] for Q in P} != set(CM): stop("onprep 조각 집합 ≠ 성분 표")
    return P
P_ON = load_on(ONP); P_Q = load_on(ONQ) if ONQ != "-" else None
COMPS = sorted(set(CM.values())); BYC = collections.defaultdict(list)
for Q in P_ON: BYC[Q["comp"]].append(Q)
BYCQ = collections.defaultdict(list)
for Q in (P_Q or []): BYCQ[Q["comp"]].append(Q)
DEV = DSET.startswith("dev-"); KEYS = {(Q["src"], Q["piece"]) for Q in P_ON}
if L2D != "-":
    L2TD, L2SC = L2D.split(",")
QA = {"onprep": fsha(ONP), "onprep q8": fsha(ONQ) if P_Q else None, "성분 표": fsha(INV), "조각": len(P_ON), "성분": len(COMPS)}
# ── 점수원 ──
def fV0(S):
    X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
_SELM = None
def l2_heads():
    """L2 · L2m head 는 동결 선택자(frozen/selectors) 와 resolver 로만 얻는다(합본을 직접 읽어 키를 고르는 우회 없음)."""
    global _SELM
    if _SELM is None:
        import importlib.util
        sp = importlib.util.spec_from_file_location("confirm_selectors", os.path.join(os.path.dirname(os.path.abspath(__file__)), "confirm_selectors.py")); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
        SD = os.path.join(os.path.dirname(os.path.normpath(MD)), "selectors"); base = os.path.dirname(os.path.dirname(os.path.normpath(MD)))
        _SELM = m.require_pair(base, os.path.join(SD, "L2-head.json"), os.path.join(SD, "L2m-head.json"))
    return _SELM
def pkl(p):
    if p["점수"] == "l2":
        if fsha(os.path.join(MD, p["모형 pkl"])) != p["모형 pkl sha256"]: stop(f"모형 pkl 해시 {p['키']}")
        return l2_heads()
    pp = os.path.join(MD, p["모형 pkl"])
    if fsha(pp) != p["모형 pkl sha256"]: stop(f"모형 pkl 해시 {p['키']}")
    return pickle.load(open(pp, "rb"))
ST = {}
def load_st(kind):
    """final_aux.load_st 와 같은 대조(무음 목록 · held 무늬 · 비보류 점수 유한 [0, 1] · 개수 · onprep 무늬)."""
    if kind in ST: return ST[kind]
    if STD == "-": ST[kind] = None; return None
    TL = {}; nexp = 0
    for l in open(os.path.join(STD, "ticks.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if (r["src"], r["piece"]) not in KEYS:
            if DEV: continue
            stop(f"{kind} ticks 여분 조각 {r['piece']}")
        TL[(r["src"], r["piece"])] = {j: H for j, _, H in r["sil"]}; nexp += sum(1 for j, _, H in r["sil"] for h in H if not h)
    pat = os.path.join(STD, "score_*.jsonl") if kind == "st_mixed" else os.path.join(STD, "user", "score_*.jsonl")
    SC = {}; nfin = 0; bad = 0; files = sorted(glob.glob(pat))
    for p in files:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); key = (r["src"], r["piece"])
            if key not in KEYS:
                if DEV: continue
                stop(f"{kind} 점수 여분 조각 {key}")
            if key in SC: stop(f"{kind} 조각 중복 {key}")
            js = [j for j, _ in r["p"]]
            if len(js) != len(set(js)) or set(js) != set(TL[key]): stop(f"{kind} 무음 목록 {key}")
            dd = {}
            for j, ps in r["p"]:
                H = TL[key][j]
                if len(ps) != len(H) or any((v is None) != h for v, h in zip(ps, H)): stop(f"{kind} held 무늬 {key} {j}")
                for v in ps:
                    if v is None: continue
                    nfin += 1; bad += not (np.isfinite(v) and 0 <= v <= 1)
                dd[j] = np.array([np.nan if v is None else v for v in ps], float)
            SC[key] = dd
    if set(SC) != set(TL) or bad or nfin != nexp: stop(f"{kind} 점수 이상 조각 {len(SC)}/{len(TL)} bad {bad} 수 {nfin}/{nexp}")
    IDX = {}
    for P in P_ON:
        for j, S in enumerate(P["sil"][POL]):
            v = SC[(P["src"], P["piece"])][j]
            if len(v) != len(S["t"]) or not np.array_equal(np.isnan(v), S["held"]): stop(f"{kind} onprep 무늬")
            IDX[id(S)] = v
    QA[kind] = {"비보류 점수": nfin, "기대": nexp, "파일 sha": {os.path.basename(p): fsha(p) for p in files}, "ticks sha": fsha(os.path.join(STD, "ticks.jsonl"))}
    ST[kind] = lambda S: IDX[id(S)]; return ST[kind]
L2 = {}
def l2_rows():
    """l2_fold.py L26-50 과 같은 ROWS(id(S) → (idx, full(n,7), m(n,3))) · 합본 점수 + 새 글 점수 · 누락 · 중복 · 비유한이면 멈춤."""
    if "ROWS" in L2: return L2["ROWS"]
    if L2D == "-": L2["ROWS"] = None; return None
    SC = {}
    for p in ([B12] if B12 != "-" else []) + [L2SC]:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in SC: stop(f"L2 점수 중복 {r['id']}")
            if not (math.isfinite(r["p"]) and 0 <= r["p"] <= 1): stop(f"L2 점수 범위 {r}")
            SC[r["id"]] = r["p"]
    NEW = {json.loads(l)["id"] for l in open(os.path.join(L2TD, "new_texts.jsonl"), encoding="utf-8")}
    if not NEW <= set(SC): stop("L2 새 글 점수 누락")
    lg = lambda p: float(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))))
    OP = {(P["src"], P["piece"]): P for P in P_ON}; TT = {}
    for l in open(os.path.join(L2TD, "tick_text.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if (r["src"], r["piece"]) not in KEYS:
            if DEV: continue
            stop(f"L2 대응표 여분 조각 {r['piece']}")
        TT[(r["src"], r["piece"])] = {j: row for j, row in r["p"]}
    if set(TT) != set(OP): stop("L2 조각 목록")
    ROWS = {}
    OQ = {(P["src"], P["piece"]): P for P in (P_Q or [])}                       # 개발 사본: 경량판 onprep 무음에도 같은 글 대응을 붙인다(tick 구조는 원판과 같음 · VAP 열만 8비트)
    for key, P in list(OP.items()) + [(k, v) for k, v in OQ.items()]:
        for j, S in enumerate(P["sil"][POL]):
            row = TT[key][j]
            if len(row) != len(S["t"]): stop(f"L2 tick 수 {key} {j}")
            X = S["X"]; ok = np.isfinite(X).all(1); idx, fu, mm = [], [], []
            for q in range(len(X)):
                if not ok[q] or row[q] is None: continue
                fid, emp = row[q]
                if not emp and fid not in SC: stop(f"L2 글 점수 없음 {fid}")
                pL = 0.5 if emp else SC[fid]
                base = [float(X[q, 0]), lg(pL), float(emp)]; idx.append(q); fu.append(base + [float(v) for v in X[q, 2:6]]); mm.append(base)
            ROWS[id(S)] = (np.array(idx, np.int64), np.array(fu, float).reshape(-1, 7), np.array(mm, float).reshape(-1, 3))
    QA["l2"] = {"새 글": len(NEW), "점수 파일 sha": {os.path.basename(p): fsha(p) for p in ([B12] if B12 != "-" else []) + [L2SC]},
                "tick_text sha": fsha(os.path.join(L2TD, "tick_text.jsonl"))}
    L2["ROWS"] = ROWS; return ROWS
def l2_scorer(H, arm, ROWS):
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
def score_of(p):
    """(f, der, θ) 또는 None(점수원 없음 · 미계산)."""
    kind, m = p["점수"], p["시간 규칙"]["m"]
    if kind == "model":
        D = pkl(p)
        if list(D["rule"]) != [1, m]: stop(f"시간 규칙 {p['키']} {D['rule']}")
        return F["cached"](F["scorer"](D["model"], D["cols"])), F["make_der"](D["rule"]), p["θ"]
    if kind == "v0": return F["cached"](fV0), v0p(1, m, WAIT), p["θ"]
    if kind == "t8": return F["cached"](F["scorer"](pkl(p), [1])), v0p(1, m, WAIT), p["θ"]
    if kind == "fix": return F["cached"](lambda S: np.ones(len(S["t"]))), v0p(1, p["d"], WAIT), (0.5 if p["d"] is not None else None)
    if kind in ("st_mixed", "st_user"):
        f = load_st(kind); return None if f is None else (f, v0p(1, m, WAIT), p["θ"])
    if kind == "l2":
        R_ = l2_rows(); return None if R_ is None else (l2_scorer(pkl(p), p["arm"], R_), v0p(1, m, WAIT), p["θ"])
    stop(f"점수 종류 {kind}")
def counts(byc, f, der, th, allP):
    out = {}
    for c in COMPS:
        cc = OnRegion(byc[c], POL, f, der).count(th); out[c] = {k: float(cc[k]) for k in K9}
        r = out[c]
        if any((not math.isfinite(v)) or v < 0 for v in r.values()) or r["sa1.5"] > r["s"] or r["hi"] > r["h"] or r["speech"] > r["fires"]: stop(f"계수 제약 {c}")
    tot = OnRegion(allP, POL, f, der).count(th)
    for k in K9:
        if abs(sum(out[c][k] for c in COMPS) - tot[k]) > 1e-6: stop(f"가법성 {k}")
    return out, {k: float(tot[k]) for k in K9}
RES = {}; NOT = {}; DEN = None
for p in REG["정책"]:
    q8 = p.get("VAP") == "q8"
    if q8 and P_Q is None: NOT[p["키"]] = "경량판 onprep 없음"; continue
    s = score_of(p)
    if s is None: NOT[p["키"]] = "점수원 없음"; continue
    f, der, th = s; byc, allP = (BYCQ, P_Q) if q8 else (BYC, P_ON)
    per, tot = counts(byc, f, der, th, allP)
    den = {c: (per[c]["s"], per[c]["h"], per[c]["min"]) for c in COMPS}
    if DEN is None: DEN = den
    elif den != DEN: stop(f"정책 간 분모 다름 {p['키']}")
    RES[p["키"]] = {"이름": p["이름"], "역할": p["역할"], "lambda": p["λ*"], "theta": th, **({"d": p["d"]} if p["점수"] == "fix" else {}), "counts": per, "합계": tot,
                    "U1.5": tot["sa1.5"] / tot["s"] if tot["s"] else None}
    grid = p.get("θ 격자") or p.get("d 격자")          # λ 전체 곡선 — 평가 θ 는 위의 λ* θ 그대로
    if grid:
        curve = {}
        for l, v in grid.items():
            if p["점수"] == "fix": ff, dd, tt = F["cached"](lambda S: np.ones(len(S["t"]))), v0p(1, v if v is not None else 9e9, WAIT), (0.5 if v is not None else None)
            else: ff, dd, tt = f, der, v
            c = OnRegion(allP, POL, ff, dd).count(tt); curve[l] = {k: float(c[k]) for k in K9}
        RES[p["키"]]["λ 곡선"] = curve
    print("SCOREPOL", p["키"], f"U1.5 {int(tot['sa1.5'])}/{int(tot['s'])}", "응답", int(tot["fires"]), "hi", int(tot["hi"]), "speech", int(tot["speech"]), flush=True)
# 출력 둘: OUT = 엄격 스키마(r1-confirm-counts-1 · 두 독립 통계 구현이 같은 bytes 를 읽음 · min 외 계수는 JSON 정수) · OUT.meta.json = 이름 · 합계 · QA · 미계산
def strict(r, p):
    d = {"role": r["역할"], "lambda": r["lambda"], "theta": r["theta"],
         "counts": {c: {k: (v if k == "min" else int(round(v))) for k, v in cc.items()} for c, cc in r["counts"].items()}}
    for c, cc in r["counts"].items():
        for k, v in cc.items():
            if k != "min" and abs(v - round(v)) > 1e-9: stop(f"비정수 계수 {c} {k}")
    if p["적격"] is not None: d["eligible"] = bool(p["적격"])
    return d
PK = {p["키"]: p for p in REG["정책"]}
out = {"schema": "r1-confirm-counts-1", "dataset": DSET, "components": COMPS, "policies": {k: strict(r, PK[k]) for k, r in RES.items()},
       "constants": {"alpha": "127/2448", "beta": "41/5.365361111111111", "delta": 0.016241, "B": 10000, "seed": 20261110}}
meta = {"계수표 sha256": None, "정책": {k: {kk: vv for kk, vv in r.items() if kk != "counts"} for k, r in RES.items()}, "미계산": NOT,
        "등록표 sha256": fsha(POLF), "fdtx sha256": FDTX_SHA, "QA": QA, "script sha256": fsha(os.path.abspath(__file__)), "초": round(time.time() - t0)}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1); meta["계수표 sha256"] = fsha(OUT)
json.dump(meta, open(OUT + ".meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("SCOREDONE", len(RES), "정책", "미계산", len(NOT), meta["초"], "초", meta["계수표 sha256"][:16], flush=True)
