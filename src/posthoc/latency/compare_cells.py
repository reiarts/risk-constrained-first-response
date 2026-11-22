"""모의 지연 평가(보강 계획 v0.4a) — 칸별 pooled 지표 · 선택 규칙 · 진입 대비 · 부품 효과(성분 대응 재표집 B 10,000 · seed 20261117 · ratio-of-sums · outer 115성분).
주 조건: 기준선 = E0:trace P0:F · 후보 = E0:trace P1:F · E1:fix0.5 P0:F · E1:fix0.5 P1:F. 선택 = 합산 R₁ ≤ A0 · R₂ ≤ B0 인 후보 중 U1.5 점추정 최대(동률이면 E0 쪽).
진입 = 선택 − 기준선 ≥ +3%p(절대 · 전체 SHIFT 분모) 이고 명목 95% 하한 > 0. 선택 후 개발 screen 이다.
사용(phd-vap1-snap): python3 compare_cells.py <fdtx_v4.py> <out.json> <cell pkl ...>
"""
import sys, json, pickle, collections
import numpy as np
FX, OUT = sys.argv[1:3]; FILES = sys.argv[3:]
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; L = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), L)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
A0, B0 = L["A0"], L["B0"]; K = ("s", "sa1.5", "h", "hi", "speech", "min", "fires")
C = {}
for f in FILES:
    R = pickle.load(open(f, "rb")); cond = R["info"]["조건"]
    for arm, v in R["판"].items(): C[f"{cond}|{arm}"] = v
comps = sorted(set.intersection(*[set(v["per"]) for v in C.values()]))
M = {k: np.array([[v["per"][c][x] for x in K] for c in comps], float) for k, v in C.items()}
def met(m): s = m.sum(0); return np.array([s[1] / s[0], s[3] / s[2], s[4] / (s[5] / 60), s[6]])
rng = np.random.default_rng(20261117); IDX = [rng.integers(0, len(comps), len(comps)) for _ in range(10000)]
def diff(a, b):
    d = met(M[a]) - met(M[b]); bs = np.array([met(M[a][i]) - met(M[b][i]) for i in IDX]); lo, hi = np.quantile(bs, .025, 0), np.quantile(bs, .975, 0)
    return {"U1.5 %p": [d[0] * 100, lo[0] * 100, hi[0] * 100], "R1 %p": [d[1] * 100, lo[1] * 100, hi[1] * 100], "R2/h": [d[2], lo[2], hi[2]]}
out = {"A0": A0, "B0": B0, "성분": len(comps), "칸": {}}
for k in sorted(M):
    m = met(M[k]); out["칸"][k] = {"U1.5": m[0], "R1": m[1], "R2/h": m[2], "응답": int(m[3]), "예산 통과": bool(m[1] <= A0 + 1e-12 and m[2] <= B0 + 1e-9), "λ": [C[k]["겹"][i]["λ"] for i in range(5)]}
base = "E0:trace|P0:F"; cands = ["E0:trace|P1:F", "E1:fix0.5|P0:F", "E1:fix0.5|P1:F"]
if base in M and all(c in M for c in cands):
    ok = [c for c in cands if out["칸"][c]["예산 통과"]]
    pick = max(ok, key=lambda c: (round(out["칸"][c]["U1.5"], 12), c.startswith("E0"))) if ok else None
    out["선택"] = {"후보 통과": ok, "선택 칸": pick}
    if pick:
        d = diff(pick, base); out["선택"]["선택 − 기준선"] = d; out["선택"]["진입"] = bool(d["U1.5 %p"][0] >= 3.0 and d["U1.5 %p"][1] > 0)
    out["부품 효과(F)"] = {nm: diff(a, b) for nm, (a, b) in {"정책 · E0": ("E0:trace|P1:F", "E0:trace|P0:F"), "정책 · E1": ("E1:fix0.5|P1:F", "E1:fix0.5|P0:F"),
                                                         "앞단 · P0": ("E1:fix0.5|P0:F", "E0:trace|P0:F"), "앞단 · P1": ("E1:fix0.5|P1:F", "E0:trace|P1:F")}.items()}
    gk = {"정책 · E0": ("E0:trace|P1:G", "E0:trace|P0:G"), "정책 · E1": ("E1:fix0.5|P1:G", "E1:fix0.5|P0:G"), "앞단 · P0": ("E1:fix0.5|P0:G", "E0:trace|P0:G"), "앞단 · P1": ("E1:fix0.5|P1:G", "E0:trace|P1:G")}
    out["부품 효과(G · 기술)"] = {nm: diff(a, b) for nm, (a, b) in gk.items() if a in M and b in M}
    out["F − G(같은 칸 · 기술)"] = {c.split("|")[0] + "|" + c.split("|")[1][:2]: diff(c, c[:-1] + "G") for c in [base] + cands if c[:-1] + "G" in M}
if "orig|R★:F" in M: out["참고 R★"] = {"F": out["칸"]["orig|R★:F"], "G": out["칸"].get("orig|R★:G")}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for k, v in out["칸"].items(): print("CELL", k, round(v["U1.5"] * 100, 2), round(v["R1"] * 100, 3), round(v["R2/h"], 2), v["응답"], "통과" if v["예산 통과"] else "초과", v["λ"])
print("PICK", json.dumps(out.get("선택"), ensure_ascii=False, default=float))
print("PARTS", json.dumps(out.get("부품 효과(F)"), ensure_ascii=False, default=float))
