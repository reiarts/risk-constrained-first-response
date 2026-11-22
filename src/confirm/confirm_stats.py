# -*- coding: utf-8 -*-
"""confirm_stats — 확인 실행기 단계 11: 성분별 계수표(r1-confirm-counts-1) → 정책 지표 · 대비 구간 · H1 · H2 판정.
독립성: 사전 등록한 분석 계획 문장만으로 짰고, 독립 재구현 통계와 교차 대조(stats_cross.py)할 수 있도록 **연산 순서만 맞췄다**
  (R₂ = speech × 60 / min · %p 표시 구간 = 표본마다 × 100 뒤 백분위 · 점추정 표시 = 원값 × 100) — 판정 규칙은 분석 계획 그대로다.
규칙(사전 등록 분석 계획):
  [지표] U_d = 합 sa_d / 합 s · R₁ = 합 hi / 합 h · R₂ = 합 speech × 60 / 합 min · 위험 gate = R₁ ≤ α 이고 R₂ ≤ β(원 허용선) · 적격 아님(λ 없음)이면 gate 실패.
  [재표집] 성분 정렬 · default_rng(20261110) · integers(0, n, (10000, n)) 한 번 · 모든 정책 · 대비 · 지표 공유 · ratio-of-sums · 유효 draw 는 지표별 분모 > 0 ·
     무효 개수 × 100 > B 이면 "미판정(정밀도)"(정확히 1% 는 판정 · 정수 조건) · 원 분모 합 0 또는 성분 < 2 이면 "미판정(자료)" · 백분위 numpy linear.
  기술 장애(멈춤 · 종료 2): 필드 · 중복 키 · 비유한 · bool · 비정수(min 외) · 음수 · 누적 제약(sa1.0 ≤ sa1.5 ≤ sa2.0 ≤ s · hi ≤ h · speech ≤ fires · sa2.0 ≤ fires · hi ≤ fires) ·
     정책 간 성분별 s · h · min 불일치 · role/λ/θ/eligible 타입 · 일관성(eligible 은 bool · λ 없음이면 eligible 거짓 · θ 없음인데 응답 > 0) · 상수 정확 값 · 타입 · dataset 문자열.
  [가설] H1 = F−B U1.5 원확률 하한 > 0(strict) 그리고 F gate · H2 = H1 성립일 때만 · F−G 하한 > −δ(strict) 그리고 F · G gate · 구간 미판정이면 그 가설도 같은 원인의 미판정.
사용: python -I confirm_stats.py <confirm_counts.json> <출력 json>"""
import sys, os, json, math, hashlib
from fractions import Fraction
import numpy as np
K9 = ("s", "sa1.0", "sa1.5", "sa2.0", "h", "hi", "speech", "min", "fires")
MET = {"U1.0": ("sa1.0", "s", 1.0, 100.0, "pp"), "U1.5": ("sa1.5", "s", 1.0, 100.0, "pp"), "U2.0": ("sa2.0", "s", 1.0, 100.0, "pp"),
       "R1": ("hi", "h", 1.0, 100.0, "pp"), "R2": ("speech", "min", 60.0, 1.0, "회/시")}
class Tech(Exception): pass
def tech(m): raise Tech(m)
def nodup(ps):
    d = {}
    for k, v in ps:
        if k in d: tech(f"중복 JSON 키 {k}")
        d[k] = v
    return d
def num(x, where, allow_none=False):
    if x is None and allow_none: return
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x): tech(f"{where} 수 아님")
def load(p):
    raw = open(p, "rb").read()
    d = json.loads(raw.decode("utf-8"), object_pairs_hook=nodup, parse_constant=lambda x: tech(f"비유한 {x}"))
    if not isinstance(d, dict) or set(d) != {"schema", "dataset", "components", "policies", "constants"} or d["schema"] != "r1-confirm-counts-1": tech("계수표 필드 · schema")
    if not isinstance(d["dataset"], str) or not d["dataset"].strip(): tech("dataset 문자열")
    C = d["components"]
    if not isinstance(C, list) or C != sorted(C) or len(set(C)) != len(C) or not all(isinstance(c, str) and c.strip() for c in C): tech("성분 목록")
    K = d["constants"]
    if not isinstance(K, dict) or set(K) != {"alpha", "beta", "delta", "B", "seed"}: tech("상수 필드")
    if K["alpha"] != "127/2448" or K["beta"] != "41/5.365361111111111" or type(K["delta"]) is not float or K["delta"] != 0.016241 or type(K["B"]) is not int or K["B"] != 10000 or type(K["seed"]) is not int or K["seed"] != 20261110: tech("상수 값 · 타입")
    P = d["policies"]
    if not isinstance(P, dict) or not {"F", "G", "B"} <= set(P): tech("F · G · B 필요")
    for k, p in P.items():
        if not isinstance(p, dict) or set(p) - {"role", "lambda", "theta", "counts", "eligible"} or not {"role", "lambda", "theta", "counts"} <= set(p): tech(f"정책 필드 {k}")
        if not isinstance(p["role"], str) or not p["role"].strip(): tech(f"role {k}")
        num(p["lambda"], f"λ {k}", True); num(p["theta"], f"θ {k}", True)
        if p["theta"] is not None and not 0.0 <= p["theta"] <= 1.0: tech(f"θ 범위 {k}")
        if "eligible" in p:
            if not isinstance(p["eligible"], bool): tech(f"eligible 타입 {k}")
            if p["lambda"] is None and p["eligible"]: tech(f"λ 없음인데 적격 {k}")
        if set(p["counts"]) != set(C): tech(f"정책 성분 {k}")
        for c, r in p["counts"].items():
            if not isinstance(r, dict) or set(r) != set(K9): tech(f"계수 칸 {k} {c}")
            for f, v in r.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0: tech(f"계수 값 {k} {c} {f}")
                if f != "min" and type(v) is not int: tech(f"비정수 계수 {k} {c} {f}")
            if not (r["sa1.0"] <= r["sa1.5"] <= r["sa2.0"] <= r["s"] and r["hi"] <= r["h"] and r["speech"] <= r["fires"] and r["sa2.0"] <= r["fires"] and r["hi"] <= r["fires"]): tech(f"계수 제약 {k} {c}")
        if p["theta"] is None and sum(r["fires"] for r in p["counts"].values()) > 0: tech(f"θ 없음인데 응답 {k}")
    for c in C:
        if len({(p["counts"][c]["s"], p["counts"][c]["h"], p["counts"][c]["min"]) for p in P.values()}) != 1: tech(f"정책 간 분모 다름 {c}")
    return d, raw
def state(n, oden, nv, B):
    if n < 2 or oden <= 0: return "미판정(자료)"
    return "미판정(정밀도)" if (B - nv) * 100 > B else "판정"
def summ(pt, raw, den, n, oden, B, disp, unit, sraw=None, spt=None):
    """sraw · spt = 표시 단위 표본 · 점추정(대비는 곱셈을 먼저: (분자 × 배율 × 표시) / 분모 · 연산 순서 정규화). 없으면 원단위 × 표시."""
    v = den > 0; nv = int(v.sum()); st = state(n, oden, nv, B)
    sraw = raw * disp if sraw is None else sraw; spt = (None if pt is None else pt * disp) if spt is None else spt
    o = {"점추정(원단위)": None if pt is None else float(pt), "점추정(표시)": None if spt is None else float(spt), "표시 단위": unit, "상태": st,
         "유효 draw": nv, "무효 draw": int(B - nv), "CI95(표시)": None, "하한 97.5(원단위)": None, "상한 97.5(원단위)": None}
    if st == "판정":
        q = np.percentile(sraw[v], [2.5, 97.5], method="linear"); r = np.percentile(raw[v], [2.5, 97.5], method="linear")
        o.update({"CI95(표시)": [float(q[0]), float(q[1])], "하한 97.5(원단위)": float(r[0]), "상한 97.5(원단위)": float(r[1])})
    return o
def main(inp, out):
    d, raw = load(inp); C = d["components"]; P = d["policies"]; K = d["constants"]; n = len(C); B = K["B"]
    A = float(Fraction(127, 2448)); Bt = 41 / 5.365361111111111; dlt = K["delta"]
    M = {k: {f: np.array([p["counts"][c][f] for c in C], float) for f in K9} for k, p in P.items()}
    idx = np.random.default_rng(K["seed"]).integers(0, n, (B, n)) if n else np.zeros((B, 0), np.int64)
    POL = {}
    for k, z in M.items():
        t = {f: float(z[f].sum()) for f in K9}; mm = {}
        for m, (nu, de, rate, disp, unit) in MET.items():
            dd = z[de][idx].sum(1); nn = z[nu][idx].sum(1); rr = np.divide(nn * rate, dd, out=np.full(B, np.nan), where=dd > 0)
            pt = t[nu] * rate / t[de] if t[de] > 0 else None; mm[m] = summ(pt, rr, dd, n, t[de], B, disp, unit)
        elig = P[k].get("eligible", P[k]["lambda"] is not None)
        R1, R2 = mm["R1"]["점추정(원단위)"], mm["R2"]["점추정(원단위)"]
        gate = bool(elig and R1 is not None and R2 is not None and R1 <= A and R2 <= Bt)
        POL[k] = {"원 계수": {f: (t[f] if f == "min" else int(t[f])) for f in K9}, "지표": mm, "적격": bool(elig), "위험 gate": gate}
    CON = {}
    for k in P:
        if k == "F": continue
        mm = {}
        for m, (nu, de, rate, disp, unit) in MET.items():
            dn = M["F"][nu] - M[k][nu]; de_ = M["F"][de]; od = float(de_.sum())
            DD = de_[idx].sum(1); NN = dn[idx].sum(1); rr = np.divide(NN * rate, DD, out=np.full(B, np.nan), where=DD > 0)
            pt = float(dn.sum()) * rate / od if od > 0 else None
            sr = np.divide((NN * rate) * disp, DD, out=np.full(B, np.nan), where=DD > 0); sp = float((dn.sum() * rate) * disp / od) if od > 0 else None
            mm[m] = summ(pt, rr, DD, n, od, B, disp, unit, sr, sp)
        CON[f"F-{k}"] = mm
    fb, fg = CON["F-B"]["U1.5"], CON["F-G"]["U1.5"]
    h1 = fb["상태"] if fb["상태"] != "판정" else ("성립" if (POL["F"]["위험 gate"] and fb["하한 97.5(원단위)"] > 0) else "불성립")
    if h1 != "성립": h2 = "검정 안 함(고정 순서)"
    elif fg["상태"] != "판정": h2 = fg["상태"]
    else: h2 = "성립" if (POL["F"]["위험 gate"] and POL["G"]["위험 gate"] and fg["하한 97.5(원단위)"] > -dlt) else "불성립"
    res = {"schema": "r1-confirm-stats-main-2", "dataset": d["dataset"], "성분": n, "정책 키": sorted(P), "입력 sha256": hashlib.sha256(raw).hexdigest(),
           "재표집": {"B": B, "seed": K["seed"], "index sha256": hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()}, "상수": {"alpha": A, "beta": Bt, "delta": dlt},
           "정책": POL, "대비": CON,
           "H1": {"판독": h1, "F−B U1.5 하한(원단위)": fb["하한 97.5(원단위)"], "F gate": POL["F"]["위험 gate"], "B gate(보고만)": POL["B"]["위험 gate"]},
           "H2": {"판독": h2, "F−G U1.5 하한(원단위)": fg["하한 97.5(원단위)"], "−δ": -dlt, "F gate": POL["F"]["위험 gate"], "G gate": POL["G"]["위험 gate"]},
           "script sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()}
    if os.path.exists(out): tech(f"이미 있음 {out}")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("STATSDONE", "H1", h1, "H2", h2, flush=True)
if __name__ == "__main__":
    try: main(sys.argv[1], sys.argv[2])
    except Tech as e: print("STATSTECH", e, flush=True); sys.exit(2)
