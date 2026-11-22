# -*- coding: utf-8 -*-
"""posthoc_lamcount — 운영점 재계수(부록 B-3 표의 입력): 확인 실행 전에 동결한 정책표(policies.json)의 λ 별 θ 격자(71517 최종 cal)를
저장된 확인 onprep 에 그대로 적용해 **성분별 · λ 별** 계수를 낸다. 계수 식은 확인 실행 채점 코드 confirm_score.py(f0103793…)의 model · v0 경로를 그대로 옮겼다.
새 θ · λ 를 고르지 않는다. 앞단 재추론 · 재학습 · GPU 없음. 확인 실행 산출(counts · stats · COMPLETE · ROOT)은 읽기만 한다.
검산(어긋나면 멈춤): ① λ* 의 성분별 계수 = 저장 confirm_counts.json ② λ 별 합계 = 저장 meta 'λ 곡선' ③ 성분 합 = 전체(가법성) ④ 정책 간 성분별 분모 같음.
사용(phd-vap1-snap · CPU · 읽기 전용 마운트):
  python3 -I posthoc_lamcount.py <policies.json> <모형 폴더> <fdtx_v4.py> <onprep.pkl> <inventory json> <confirm_counts.json> <출력 jsonl> [정책키,...]"""
import sys, os, json, math, pickle, hashlib, collections, time
import numpy as np
K9 = ("s", "sa1.0", "sa1.5", "sa2.0", "h", "hi", "speech", "min", "fires")
FDTX_SHA = "d2517fcc8b03d897204cfb9612bcc1877d54833693098a654320a29fe2edf652"
NAME = {"F": "F8", "G": "GBDT", "F16": "F16", "B": "B"}
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("B3STOP", m, flush=True); sys.exit(2)
POLF, MD, FX, ONP, INV, CNT, OUT = sys.argv[1:8]
KEYS = sys.argv[8].split(",") if len(sys.argv) > 8 else ["F", "G", "F16", "B"]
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
CM = {}
for r in json.load(open(INV, encoding="utf-8")):
    if r["file"] in CM: stop(f"성분 표 중복 {r['file']}")
    CM[r["file"]] = r["component"]
X = pickle.load(open(ONP, "rb")); P_ON = X[0] if isinstance(X, tuple) else X
for Q in P_ON:
    if Q["piece"] not in CM: stop(f"성분 없는 조각 {Q['piece']}")
    Q["comp"] = CM[Q["piece"]]
if {Q["piece"] for Q in P_ON} != set(CM): stop("onprep 조각 집합 ≠ 성분 표")
COMPS = sorted(set(CM.values())); BYC = collections.defaultdict(list)
for Q in P_ON: BYC[Q["comp"]].append(Q)
CNTD = json.load(open(CNT, encoding="utf-8")); META = json.load(open(CNT + ".meta.json", encoding="utf-8"))
if CNTD["components"] != COMPS: stop("성분 목록 ≠ 저장 계수표")
def fV0(S):
    X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
PK = {p["키"]: p for p in REG["정책"]}
rows = []; DEN = None; QA = {}
for key in KEYS:
    p = PK[key]; m = p["시간 규칙"]["m"]
    if p["점수"] == "model":
        pp = os.path.join(MD, p["모형 pkl"])
        if fsha(pp) != p["모형 pkl sha256"]: stop(f"모형 pkl 해시 {key}")
        D = pickle.load(open(pp, "rb"))
        if list(D["rule"]) != [1, m]: stop(f"시간 규칙 {key}")
        f, der = F["cached"](F["scorer"](D["model"], D["cols"])), F["make_der"](D["rule"])
    elif p["점수"] == "v0":
        f, der = F["cached"](fV0), v0p(1, m, WAIT)
    else: stop(f"이 사후 분석 범위 밖 점수 종류 {key}")
    grid = p["θ 격자"]; lamstar = f"{float(p['λ*']):.1f}"
    if abs(grid[lamstar] - p["θ"]) > 0: stop(f"λ* θ ≠ 격자 {key}")
    nchk = 0
    for l, th in grid.items():
        per = {}
        for c in COMPS:
            cc = OnRegion(BYC[c], POL, f, der).count(th); r = {k: float(cc[k]) for k in K9}
            if any((not math.isfinite(v)) or v < 0 for v in r.values()) or r["sa1.5"] > r["s"] or r["hi"] > r["h"] or r["speech"] > r["fires"]: stop(f"계수 제약 {key} {l} {c}")
            per[c] = r
        tot = {k: sum(per[c][k] for c in COMPS) for k in K9}
        mc = META["정책"][key]["λ 곡선"][l]
        for k in K9:
            if abs(tot[k] - mc[k]) > 1e-6: stop(f"② λ 곡선 합계 불일치 {key} λ{l} {k} {tot[k]} {mc[k]}")
        if l == lamstar:
            sc = CNTD["policies"][key]["counts"]
            for c in COMPS:
                for k in K9:
                    if abs(per[c][k] - sc[c][k]) > 1e-6: stop(f"① λ* 성분 계수 불일치 {key} {c} {k}")
            nchk += 1
        den = {c: (per[c]["s"], per[c]["h"], per[c]["min"]) for c in COMPS}
        if DEN is None: DEN = den
        elif den != DEN: stop(f"④ 분모 다름 {key} {l}")
        for c in COMPS:
            rows.append({"model": NAME[key], "key": key, "lambda_": l, "theta": th, "component": c, **per[c]})
        print("B3LAM", key, l, th, f"U1.5 {int(tot['sa1.5'])}/{int(tot['s'])}", "hi", int(tot["hi"]), "speech", int(tot["speech"]), flush=True)
    if nchk != 1: stop(f"λ* 검산 횟수 {key} {nchk}")
    QA[key] = {"λ*": lamstar, "θ 격자": grid, "모형 pkl sha256": p.get("모형 pkl sha256")}
with open(OUT, "w", encoding="utf-8") as fo:
    for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
meta = {"출력 sha256": fsha(OUT), "입력 sha256": {"policies": fsha(POLF), "onprep": fsha(ONP), "inventory": fsha(INV), "confirm_counts": fsha(CNT),
        "confirm_counts.meta": fsha(CNT + ".meta.json"), "fdtx": FDTX_SHA}, "script sha256": fsha(os.path.abspath(__file__)),
        "정책": QA, "성분": len(COMPS), "검산": "① λ* 성분 계수 = 저장 · ② λ 합계 = 저장 meta · ③ 가법성 · ④ 분모 같음 — 모두 통과", "초": round(time.time() - t0)}
json.dump(meta, open(OUT + ".meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("B3COUNTDONE", len(rows), "행", meta["초"], "초", meta["출력 sha256"][:16], flush=True)
