# -*- coding: utf-8 -*-
"""riskmatch_b3 — 부록 B-3 사후 기술표. posthoc_lamcount 의 성분별 · λ 별 계수로 다음을 낸다:
  · 같은 λ 표의 이름은 '공통 보정 예산 비교' · 읽기 라벨(같은 수준 · 비열등 등) 없음 · 가설 판정 없음 · 다중성 보정 없음.
  · 각 정책의 R₁ · R₂ 와 등록 허용선(α = 127/2448 · β = 41/5.365361111111111 /h) 통과 여부를 같이 적음.
  · 한 위험축 보간은 '관측 노드를 이은 기술용 선' · 다른 축 위험(같은 선 위 보간값)을 함께 적음 · 재표집 곡선이 목표를 못 덮은 표본은
    빠지므로 구간은 '조건부 백분위 범위'로 부르고 유효 · 제외 수를 적음.
  성분 대응 재표집 B 10000 · seed 20261110 · 모든 칸 같은 인덱스 · 사건 가중 ratio-of-sums · 점별 사후 구간.
사용: python -I riskmatch_b3.py <lamcount.jsonl> <출력 json> <자료 이름>"""
import sys, json, hashlib, os
import numpy as np
INP, OUT, NAME = sys.argv[1:4]
if os.path.exists(OUT): raise SystemExit("출력이 이미 있음")
G7 = ["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]; MAIN = ["0.4", "0.5", "0.6", "0.7", "0.8"]
CNT = ("s", "sa1.5", "h", "hi", "speech", "min")
R2T = [3.0, 4.0, 5.0, 6.0, 7.0]; R1T = [0.6, 0.8, 1.0, 1.2, 1.4]
ALPHA = 100 * 127 / 2448; BETA = 41 / 5.365361111111111
B_ = 10000; SEED = 20261110
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
D = {}
for l in open(INP, encoding="utf-8"):
    r = json.loads(l); k = (r["model"], r["lambda_"], r["component"])
    if k in D: raise SystemExit(f"중복 {k}")
    D[k] = {q: float(r[q]) for q in CNT}
MODELS = ["F8", "F16", "GBDT", "B"]
comps = sorted({c for m, l, c in D if m == "F8" and l == "0.5"}); n = len(comps)
A = {}
for m in MODELS:
    for l in G7:
        if any((m, l, c) not in D for c in comps): raise SystemExit(f"성분 빠짐 {m} {l}")
    A[m] = {q: np.array([[D[(m, l, c)][q] for c in comps] for l in G7]) for q in CNT}
for m in MODELS:
    for q in ("s", "h", "min"):
        if not np.allclose(A[m][q], A["F8"][q]): raise SystemExit(f"분모 다름 {m} {q}")
rng = np.random.default_rng(SEED); idx = rng.integers(0, n, (B_, n))
def sums(m, boot):
    if boot: return {q: A[m][q][:, idx].sum(-1) for q in CNT}
    return {q: A[m][q].sum(-1)[:, None] for q in CNT}
def metrics(S):
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"U": 100 * S["sa1.5"] / S["s"], "R1": 100 * S["hi"] / S["h"], "R2": S["speech"] / (S["min"] / 60)}
P = {m: metrics(sums(m, False)) for m in MODELS}; Bm = {m: metrics(sums(m, True)) for m in MODELS}
def ci(x):
    ok = np.isfinite(x); x = x[ok]
    return ([float(v) for v in np.percentile(x, [2.5, 97.5])] if len(x) else [None, None]), int(ok.sum())
res = {"자료": NAME, "지위": "사후 기술(확인 결과 관찰 후 · 확인 결과 해석 불변 · 가설 판정 없음 · 다중성 보정 없음)", "근거": "사후 기술 규칙(공통 보정 예산 비교 · 기술용 선)",
       "성분": n, "재표집": {"B": B_, "seed": SEED}, "입력 sha256": sha(INP), "script sha256": sha(os.path.abspath(__file__)),
       "허용선": {"R1 %": ALPHA, "R2 /h": BETA},
       "정책별 노드(점추정)": {m: {l: {**{k: float(P[m][k][i, 0]) for k in ("U", "R1", "R2")},
                                    "허용선 안": bool(P[m]["R1"][i, 0] <= ALPHA and P[m]["R2"][i, 0] <= BETA),
                                    "분자": {q: float(A[m][q][i].sum()) for q in ("sa1.5", "hi", "speech")},
                                    "분모": {q: float(A[m][q][i].sum()) for q in ("s", "h", "min")}} for i, l in enumerate(G7)} for m in MODELS}}
same = {}
for a, b in (("F8", "GBDT"), ("F16", "GBDT"), ("F8", "B")):
    rows = {}
    for i, l in enumerate(G7):
        r = {"주표" if l in MAIN else "참고": True}
        for k in ("U", "R1", "R2"):
            (lo, hi), nv = ci(Bm[a][k][i] - Bm[b][k][i])
            r[k] = {"차이": float(P[a][k][i, 0] - P[b][k][i, 0]), "사후 95% 백분위": [lo, hi], "유효": nv}
        rows[l] = r
    same[f"{a} − {b}"] = rows
res["공통 보정 예산 비교(같은 λ)"] = same
def path(R, U, O, t):
    """R 오름차순으로 노드를 이은 기술용 선에서 목표 t 의 (U, 다른 축) · 범위 밖이면 nan."""
    o = np.argsort(R, kind="stable"); r, u, ot = R[o], U[o], O[o]
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(u)) and np.all(np.isfinite(ot))) or t < r[0] or t > r[-1]: return np.nan, np.nan
    return float(np.interp(t, r, u)), float(np.interp(t, r, ot))
matched = {}
for a, b in (("F8", "GBDT"), ("F16", "GBDT")):
    out = {}
    for rk, ok_, T in (("R2", "R1", R2T), ("R1", "R2", R1T)):
        mono = {m: int(sum(np.any(np.diff(Bm[m][rk][:, j]) < 0) for j in range(B_))) for m in (a, b)}
        ties = {m: int(len(set(np.round(P[m][rk][:, 0], 12))) < len(G7)) for m in (a, b)}
        rows = {}
        for t in T:
            pa, oa = path(P[a][rk][:, 0], P[a]["U"][:, 0], P[a][ok_][:, 0], t); pb, ob = path(P[b][rk][:, 0], P[b]["U"][:, 0], P[b][ok_][:, 0], t)
            if not (np.isfinite(pa) and np.isfinite(pb)): rows[str(t)] = {"결과": "범위 밖(점추정 노드가 목표를 덮지 못함)"}; continue
            d = np.array([path(Bm[a][rk][:, j], Bm[a]["U"][:, j], Bm[a][ok_][:, j], t)[0] - path(Bm[b][rk][:, j], Bm[b]["U"][:, j], Bm[b][ok_][:, j], t)[0] for j in range(B_)])
            (lo, hi), nv = ci(d)
            rows[str(t)] = {f"{a} U": pa, f"{b} U": pb, "차이": pa - pb, f"{a} 다른 축 {ok_}": oa, f"{b} 다른 축 {ok_}": ob,
                            "조건부 백분위 범위": [lo, hi], "유효": nv, "제외": B_ - nv, "제외 %": 100 * (B_ - nv) / B_}
        out[rk] = {"목표": rows, "λ 순서와 위험 순서가 어긋난 재표집 수": mono, "점추정 노드 위험 동률": ties}
    matched[f"{a} − {b}"] = out
res["한 위험축 보간(기술용 선)"] = matched
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("B3TABLEDONE", NAME, sha(OUT)[:16])
for k, rows in same.items():
    print(k, " | ".join(f"λ{l} {r['U']['차이']:+.2f} [{r['U']['사후 95% 백분위'][0]:+.2f},{r['U']['사후 95% 백분위'][1]:+.2f}]" for l, r in rows.items()))
for k, v in matched.items():
    for rk in ("R2", "R1"):
        print(k, rk, " | ".join(f"{t}: " + (f"{r['차이']:+.2f} [{r['조건부 백분위 범위'][0]:+.2f},{r['조건부 백분위 범위'][1]:+.2f}] 제외 {r['제외 %']:.1f}%" if "차이" in r else "범위 밖") for t, r in v[rk]["목표"].items()))
