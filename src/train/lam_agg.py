# -*- coding: utf-8 -*-
"""lam_agg — λ* 집계와 δ 계산(71517 개발 OOF · 판정 아님).
사용: python -I lam_agg.py <fdtx_lam 산출 폴더> <perall.jsonl> <bl_per.jsonl> <출력.json>
  ② 정책마다 겹별 50평가 λ* · 5겹 합친 250평가 초과율 → λ*(250) · 기존 10평가 기록과 나란히.
     ⚠ 등록 절차의 λ* 는 '단일 최종 cal 의 50평가' 다. 개발 겹 판의 합친 250평가는 그 절차의 개발 근사(겹별 50평가 λ* 가 흔들리는 폭과 함께 읽음).
  ③ X_G = U_G(λ*_G) − U_B(λ*_B) 의 성분 대응 하한(ratio-of-sums · 115성분 · B 10000 · seed 20261110) → δ = (1 − 0.8) × 하한.
     같은 표본 배수로 F8 − B · F16 − B · F8 − G · F16 − G 도 함께(각 자기 λ*(250)).
멈춤: 산출 20개 미만 · θ/기존 탐침 재현 실패 · 중복 · 분모 불일치."""
import sys, json, glob, os, hashlib
import numpy as np
LD, PERALL, BLPER, OUT = sys.argv[1:5]
G7 = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.4"]; CNT = ("s", "sa1.5", "h", "hi", "speech", "min", "fires")
POL = {"F8": "E3:F8[k=1,m=0.7]", "F16": "E3:F16[k=1,m=0.7]", "GBDT": "E3:GBDT[k=1,m=0.7]", "B": "V0g6 m=0.7"}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def lam_star(rate):
    ok = [float(l) for l in G7 if rate[l] <= 0.10 + 1e-12]; return max(ok) if ok else None
fs = sorted(glob.glob(os.path.join(LD, "*.json")))
if len(fs) != 20: raise SystemExit(f"LAMAGGSTOP 산출 {len(fs)}개")
R = {t: {} for t in POL}
for f in fs:
    d = json.load(open(f, encoding="utf-8")); t = [k for k, v in POL.items() if v == d["정책"]]
    if not t or not d["θ 재현"] or d["기존 2평가 재현"] is False or d["평가"] != 50: raise SystemExit(f"LAMAGGSTOP {f}")
    if d["겹"] in R[t[0]]: raise SystemExit(f"LAMAGGSTOP 중복 {f}")
    R[t[0]][d["겹"]] = d
lam = {}
for t, dd in R.items():
    if sorted(dd) != [0, 1, 2, 3, 4]: raise SystemExit(f"LAMAGGSTOP 겹 {t}")
    pooled = {l: sum(dd[k]["초과 수"][l] for k in range(5)) / 250 for l in G7}
    old = {l: np.mean([x for k in range(5) for x in dd[k]["기존 2평가"][l]]) for l in G7}
    lam[t] = {"겹별 λ*(50)": [dd[k]["λ*(이 겹 50평가)"] for k in range(5)], "초과율(250)": pooled, "λ*(250)": lam_star(pooled),
              "초과율(기존 10)": {l: float(v) for l, v in old.items()}, "λ*(기존 10)": lam_star(old), "cal 성분": [dd[k]["cal 성분"] for k in range(5)]}
# 성분 계수
D = {}
def put(m, l, c, r):
    k = (m, l, c)
    if k in D: raise SystemExit(f"LAMAGGSTOP 중복 키 {k}")
    D[k] = {q: float(r[q]) for q in CNT}
for l in open(PERALL, encoding="utf-8"):
    r = json.loads(l); put(r["model"], r["lambda_"], r["component"], r)
for l in open(BLPER, encoding="utf-8"):
    r = json.loads(l)
    if r["군"] == POL["B"]: put("B", r["λ"], r["성분"], r)
comps = sorted({c for m, l, c in D if m == "B" and l == "0.7"})
for t in POL:
    for l in G7:
        if {c for m, ll, c in D if m == t and ll == l} != set(comps): raise SystemExit(f"LAMAGGSTOP 성분 목록 {t} {l}")
for c in comps:
    ref = D[("B", "0.7", c)]
    for t in POL:
        for l in G7:
            if any(abs(D[(t, l, c)][q] - ref[q]) > 1e-9 for q in ("s", "h", "min")): raise SystemExit(f"LAMAGGSTOP 분모 {t} {l} {c}")
rng = np.random.default_rng(20261110); n = len(comps); idx = rng.integers(0, n, (10000, n))
den = np.array([D[("B", "0.7", c)]["s"] for c in comps]); bd = den[idx].sum(1); valid = bd > 0
def at(t): return f"{lam[t]['λ*(250)']:.1f}" if lam[t]["λ*(250)"] is not None else None
def U(t):
    l = at(t); return sum(D[(t, l, c)]["sa1.5"] for c in comps) / den.sum()
def risk(t):
    l = at(t); cc = {q: sum(D[(t, l, c)][q] for c in comps) for q in CNT}
    return {"R1": cc["hi"] / cc["h"], "R2": cc["speech"] / (cc["min"] / 60), "두 상한 안": bool(cc["hi"] / cc["h"] <= 127 / 2448 and cc["speech"] / (cc["min"] / 60) <= 41 / 5.365361111111111)}
con = []
for a, b in (("GBDT", "B"), ("F8", "B"), ("F16", "B"), ("F8", "GBDT"), ("F16", "GBDT")):
    if at(a) is None or at(b) is None: con.append({"대비": f"{a} − {b}", "결과": "적격 λ 없음"}); continue
    dif = np.array([D[(a, at(a), c)]["sa1.5"] - D[(b, at(b), c)]["sa1.5"] for c in comps]); dr = 100 * dif[idx].sum(1)[valid] / bd[valid]
    con.append({"대비": f"{a}(λ{at(a)}) − {b}(λ{at(b)})", "차이_pp": float(100 * dif.sum() / den.sum()), "CI95_pp": np.percentile(dr, [2.5, 97.5]).tolist(), "유효표본": int(valid.sum())})
xg = con[0]; L = xg.get("CI95_pp", [None])[0]
res = {"범위": "71517 개발 OOF · 탐색 · 판정 아님 · 각 정책의 자기 λ*(5겹 합친 250평가 근사)", "λ*": lam,
       "U@λ*(250)": {t: (U(t) if at(t) else None) for t in POL}, "위험@λ*(250)": {t: (risk(t) if at(t) else None) for t in POL}, "대비": con,
       "X_G 하한_pp": L, "δ_pp(ρ 0.8)": (None if L is None or L <= 0 else round(0.2 * L, 4)), "X_G 하한 ≤ 0": (L is not None and L <= 0),
       "입력 sha256": {"perall": sha(PERALL), "bl_per": sha(BLPER)}, "script_sha256": sha(os.path.abspath(__file__))}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for t in POL: print(t, "겹별", lam[t]["겹별 λ*(50)"], "λ*(250)", lam[t]["λ*(250)"], "λ*(기존10)", lam[t]["λ*(기존 10)"], "U", None if not at(t) else round(U(t) * 100, 2), {l: round(v, 3) for l, v in lam[t]["초과율(250)"].items()})
for r in con: print(r)
print("δ", res["δ_pp(ρ 0.8)"], "LAMAGGDONE")
