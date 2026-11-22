"""결과 뒤 기술 대비(공개 · 주 평가 아님): 지연 조건에서 방법 간 차이와 지연 비용. 성분 대응 재표집 B 10,000 · seed 20261117 · outer 115성분."""
import pickle, json, numpy as np
K = ("s", "sa1.5", "h", "hi", "speech", "min", "fires")
C = {}
for f, cond in (("cell_orig.pkl", "orig"), ("cell_E0_trace.pkl", "E0:trace"), ("cell_E1_fix0_5.pkl", "E1:fix0.5")):
    R = pickle.load(open(f, "rb"))
    for a, v in R["판"].items(): C[f"{cond}|{a}"] = v["per"]
comps = sorted(set.intersection(*[set(v) for v in C.values()]))
M = {k: np.array([[v[c][x] for x in K] for c in comps], float) for k, v in C.items()}
def met(m): s = m.sum(0); return np.array([s[1] / s[0], s[3] / s[2], s[4] / (s[5] / 60)])
rng = np.random.default_rng(20261117); IDX = [rng.integers(0, len(comps), len(comps)) for _ in range(10000)]
def d(a, b):
    x = met(M[a]) - met(M[b]); bs = np.array([met(M[a][i]) - met(M[b][i]) for i in IDX]); lo, hi = np.quantile(bs, .025, 0), np.quantile(bs, .975, 0)
    return [round(x[0] * 100, 2), round(lo[0] * 100, 2), round(hi[0] * 100, 2)]
pairs = {"즉시 · F − B": ("orig|R★:F", "orig|B"), "E0 지연 · F − B": ("E0:trace|P0:F", "E0:trace|B"), "E1 지연 · F − B": ("E1:fix0.5|P0:F", "E1:fix0.5|B"),
         "E0 지연 · F − G": ("E0:trace|P0:F", "E0:trace|P0:G"), "지연 비용 F(E0 재선택 − 즉시)": ("E0:trace|P0:F", "orig|R★:F"), "지연 비용 B(E0 − 즉시)": ("E0:trace|B", "orig|B"),
         "지연 비용 G(E0 재선택 − 즉시)": ("E0:trace|P0:G", "orig|R★:G")}
out = {k: d(*v) for k, v in pairs.items()}
for k, v in out.items(): print(k, v)
fz = {n: pickle.load(open(f"frozen_{n}.pkl", "rb"))["동결"] for n in ("orig", "E0_trace", "E1_fix0_5")}
out["동결 정책(θ 고정 · 개발 전체 조각 · 재표집 없음)"] = {n: {k: round(v["U1.5"] * 100, 2) for k, v in z.items()} for n, z in fz.items()}
print(out["동결 정책(θ 고정 · 개발 전체 조각 · 재표집 없음)"])
json.dump(out, open("extra_ci.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
