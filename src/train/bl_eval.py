# -*- coding: utf-8 -*-
"""bl_eval — 학습 없는 비교 대상의 같은 절차 재채점(71517 · 탐색 · 판정 아님).
사용(phd-vap1-snap · /out = online · /st = Smart Turn 점수 폴더): python3 -I bl_eval.py
군(모두 fdtx_v4 의 OnRegion · sel · v0p_derived · 겹 역할 · split_cal · ext_fail 을 그대로 씀 · run_variant 의 평가 부분과 같은 계산):
  ST      Smart Turn v3.2 cpu 점수(st_ticks.py 산출) · 시작 지연 m ∈ {0.35, 0.7}
          QA: ticks.jsonl 의 held 무늬 = 점수 None 무늬 · 무음 순번 고유 · 비보류 점수 유한 [0, 1] · 개수 = 기대 · 0.50000 저장값 개수(원 확률 > 0.5 와 하네스 ≥ 0.5 차이 점검) · 입력 · 모델 해시 기록
  V0g6    VAP 단독(σ(logit VAP)) · 6특징 모두 있을 때만(현 제품 경로 gate · s32bon 의 v0 와 같은 식) · m ∈ {0.35, 0.7}
  V0va    VAP 단독 · VAP 특징만 있으면(고유 가용성) · m ∈ {0.35, 0.7}
  FIX     고정 침묵: 점수 상수 1(보류 tick 은 제외) · 무음 시작 e + max(0.35, d) 첫 tick 에 응답 · d 후보 0.35~2.50(0.05) 를 cal 에서 같은 두 상한(λ 배)으로 전수 선택(U 최대 · 동률은 작은 d) · 참고판 d = 1.0 고정
  T8DIAG  글 점수 단독(BL:T8 · 지연 0.35) 이 λ 와 무관하게 같은 U 인 이유: 겹 × λ 별 후보 수 · 실현 가능 수 · 선택 θ · 같은 U 동률 수 · cal 점수 고유값 · 계수 부호
산출 /st/bl_eval.json · /st/bl_per.jsonl(성분별 원 계수 · 대응 구간용)"""
import sys, os, json, glob, hashlib, collections
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, A0, B0, G, POL, addc, ext_fail = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"], F["addc"], F["ext_fail"]
WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
P_ON, P_OFF, A = F["load"]()
OUT = {"script": fsha(os.path.abspath(__file__)), "fdtx": fsha(FX), "onprep": F["ONP"], "군": {}, "QA": {}}; PER_ROWS = []
def evaluate(name, f, der_of, choose=None):
    """der_of(param) → 시간 규칙 · choose = None 이면 param 하나(θ 선택) · 아니면 param 후보 목록(θ 고정 0.5 · param 을 cal 에서 선택)."""
    R = {"PER": {str(l): {} for l in G}, "self_v": {str(l): [] for l in G}, "겹": {}}
    for K in range(5):
        role = A["역할"][str(K)]; cal = [P for P in P_ON if role[P["comp"]] == "cal"]; byc = collections.defaultdict(list)
        for P in P_ON:
            if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
        asg = F["split_cal"](P_ON, role); half = {h: [P for P in cal if asg[P["comp"]] == h] for h in "AB"}
        memo = {}  # (부분집합 표식, d) → 계수 · (부분집합 표식) → aggs — λ 마다 다시 세지 않는다
        def pick(Ps, lam, tag):
            if choose is None:
                if tag not in memo: memo[tag] = OnRegion(Ps, POL, f, der_of(None)).aggs()
                b, _ = sel(memo[tag], lam * A0, lam * B0); return (None, b["θ"] if b else None)
            best = None
            for d in choose:
                if (tag, d) not in memo: memo[(tag, d)] = OnRegion(Ps, POL, f, der_of(d)).count(0.5)
                c = memo[(tag, d)]; hr = c["hi"] / c["h"]; sph = c["speech"] / (c["min"] / 60); U = c["sa1.5"] / c["s"]
                if hr <= lam * A0 + 1e-12 and sph <= lam * B0 + 1e-9 and (best is None or U > best[2] + 1e-15): best = (d, 0.5, U)
            return (best[0], best[1]) if best else (None, None)
        thK = {}
        for lam in G:
            d, th = pick(cal, lam, "cal"); thK[str(lam)] = [d, th]
            dd = d if choose is not None else None
            for c_, Ps in byc.items():
                key = ("outer", c_, dd)
                if key not in memo: memo[key] = OnRegion(Ps, POL, f, der_of(dd))
                cc = memo[key].count(th if (choose is None or d is not None) else None); R["PER"][str(lam)][c_] = cc
                PER_ROWS.append({"군": name, "λ": str(lam), "겹": K, "성분": c_, **{k: cc[k] for k in ("s", "sa1.5", "h", "hi", "speech", "min", "fires")}})
            for s_, d_ in (("A", "B"), ("B", "A")):
                ds, ts = pick(half[s_], lam, s_); key = ("half", d_, ds if choose is not None else None)
                if key not in memo: memo[key] = OnRegion(half[d_], POL, f, der_of(key[2]))
                RD = memo[key]
                R["self_v"][str(lam)].append(ext_fail(RD.count(ts if (choose is None or ds is not None) else None)))
        R["겹"][K] = thK
    pooled = {}
    for lam in G:
        tot = {}
        for cc in R["PER"][str(lam)].values(): addc(tot, cc)
        pooled[str(lam)] = {"U1.5": tot["sa1.5"] / tot["s"], "끼어듦": tot["hi"] / tot["h"], "발화 중/h": tot["speech"] / (tot["min"] / 60), "두 상한": not ext_fail(tot), "자기 v": float(np.mean(R["self_v"][str(lam)]))}
    ok = [l for l in G if np.mean(R["self_v"][str(l)]) <= 0.10 + 1e-12]; ls = max(ok) if ok else None
    R["pooled"] = pooled; R["자기 λ*"] = ls; R["λ* 의 U"] = pooled[str(ls)]["U1.5"] if ls is not None else None
    del R["PER"]; OUT["군"][name] = R
    print("BLEVAL", name, {l: round(pooled[l]["U1.5"], 4) for l in ("1.0", "0.7", "0.4")}, "λ*", ls, flush=True)
# ── ST ──
TL = {}; nexp = 0
for l in open("/st/ticks.jsonl", encoding="utf-8"):
    r = json.loads(l); TL[(r["src"], r["piece"])] = {j: H for j, _, H in r["sil"]}; nexp += sum(1 for j, _, H in r["sil"] for h in H if not h)
SC = {}; n05 = 0; nfin = 0; bad = 0
for p in sorted(glob.glob("/st/score_*.jsonl")):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l); key = (r["src"], r["piece"])
        if key in SC: raise SystemExit(f"BLSTOP 조각 중복 {key}")
        js = [j for j, _ in r["p"]]
        if len(js) != len(set(js)): raise SystemExit(f"BLSTOP 무음 순번 중복 {key}")
        if set(js) != set(TL[key]): raise SystemExit(f"BLSTOP 무음 목록 불일치 {key}")
        d = {}
        for j, ps in r["p"]:
            H = TL[key][j]
            if len(ps) != len(H) or any((v is None) != h for v, h in zip(ps, H)): raise SystemExit(f"BLSTOP held 무늬 불일치 {key} {j}")
            for v in ps:
                if v is None: continue
                if not (np.isfinite(v) and 0.0 <= v <= 1.0): bad += 1
                nfin += 1; n05 += (v == 0.5)
            d[j] = np.array([np.nan if v is None else v for v in ps], float)
        SC[key] = d
if set(SC) != set(TL): raise SystemExit("BLSTOP 조각 목록 불일치")
if bad or nfin != nexp: raise SystemExit(f"BLSTOP 점수 이상 {bad} · 계산 수 {nfin} 기대 {nexp}")
OUT["QA"]["ST"] = {"비보류 점수 수": nfin, "기대": nexp, "0.50000 저장값": n05, "ticks sha": fsha("/st/ticks.jsonl"), "score sha": {os.path.basename(p): fsha(p)[:16] for p in sorted(glob.glob("/st/score_*.jsonl"))},
                   "모델 sha": fsha("/m/smart-turn-v3.2-cpu.onnx"), "st_ticks sha": fsha("/st/st_ticks.py")}
print("BLQA ST", OUT["QA"]["ST"]["비보류 점수 수"], "0.5 저장값", n05, flush=True)
IDX = {}
for P in P_ON:
    for j, S in enumerate(P["sil"][POL]):
        v = SC[(P["src"], P["piece"])][j]
        if len(v) != len(S["t"]) or not np.array_equal(np.isnan(v), S["held"]): raise SystemExit("BLSTOP onprep 과 점수 무늬 불일치")
        IDX[id(S)] = v
fST = lambda S: IDX[id(S)]
for m in (0.35, 0.7): evaluate(f"ST m={m}", fST, lambda _p, m=m: v0p(1, m, WAIT))
# ── V0 ──
def fV0(gate6):
    def f(S):
        X = S["X"]; ok = np.isfinite(X).all(1) if gate6 else np.isfinite(X[:, 0]); out = np.full(len(X), np.nan)
        out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
    return F["cached"](f)
for g6, nm in ((True, "V0g6"), (False, "V0va")):
    f = fV0(g6)
    for m in (0.35, 0.7): evaluate(f"{nm} m={m}", f, lambda _p, m=m: v0p(1, m, WAIT))
# ── 고정 침묵 ──
fone = F["cached"](lambda S: np.ones(len(S["t"])))
DGRID = [round(0.35 + 0.05 * i, 2) for i in range(int((2.50 - 0.35) / 0.05) + 1)]
evaluate("FIX d 선택", fone, lambda d: v0p(1, d if d is not None else 9e9, WAIT), choose=DGRID)
evaluate("FIX d=1.0", fone, lambda d: v0p(1, 1.0, WAIT), choose=[1.0])
# ── T8 진단 ──
diag = {}
for K in range(5):
    role = A["역할"][str(K)]; X, y, w, g, ty = F["stack"]([P for P in P_OFF if role.get(P["comp"]) == "fit"], [1], "pol")
    M = F["fit_one"]("lr", {}, X, y, w); f = F["cached"](F["scorer"](M, [1])); cal = [P for P in P_ON if role[P["comp"]] == "cal"]
    AG = OnRegion(cal, POL, f, v0p(1, 0.35, WAIT)).aggs(); vals = np.concatenate([f(S) for P in cal for S in P["sil"][POL]]); vals = vals[np.isfinite(vals)]
    rec = {"계수": float(M[1][1].coef_.ravel()[0]), "후보 수(무응답 포함)": len(AG), "cal 점수 고유값": int(len(np.unique(vals))), "최빈 값 질량": float(np.max(np.unique(vals, return_counts=True)[1]) / len(vals)) if len(vals) else None, "λ": {}}
    for lam in G:
        b, nok = sel(AG, lam * A0, lam * B0)
        feas = [(t, c) for t, c in AG if c["hi"] / c["h"] <= lam * A0 + 1e-12 and c["speech"] / (c["min"] / 60) <= lam * B0 + 1e-9]
        Ub = b["U"] if b else None
        rec["λ"][str(lam)] = {"실현 가능 수": nok, "선택 θ": b["θ"] if b else None, "U": Ub, "같은 U 동률": sum(1 for t, c in feas if Ub is not None and abs(c["sa1.5"] / c["s"] - Ub) < 1e-15), "무응답만": nok == 1 and feas and feas[0][0] is None}
    diag[K] = rec
OUT["T8 진단"] = diag; print("BLT8", {K: (d["계수"] > 0, d["후보 수(무응답 포함)"], d["cal 점수 고유값"], [d["λ"][l]["실현 가능 수"] for l in ("1.0", "0.4")]) for K, d in diag.items()}, flush=True)
json.dump(OUT, open("/st/bl_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
with open("/st/bl_per.jsonl", "w", encoding="utf-8") as fo:
    for r in PER_ROWS: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("BLEVALDONE", flush=True)
