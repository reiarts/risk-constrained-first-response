"""L2@2.4B − L2@32B 대비(SMALL-LLM-PLAN v0.1a) — 같은 사본 l2_fold_small · 군마다 각자의 자기 λ* 에서 outer 성분 계수 · 성분 대응 재표집 B 10,000 · seed 20261116 · ratio-of-sums."""
import json, collections, numpy as np
E = {v: json.load(open(f"l2f_{v}/eval.json", encoding="utf-8")) for v in ("32b", "small")}
P = {v: [json.loads(l) for l in open(f"l2f_{v}/per.jsonl", encoding="utf-8")] for v in ("32b", "small")}
K = ("s", "sa1.5", "h", "hi", "speech", "min", "fires"); out = {"LLM 단독 AUC": {v: E[v]["LLM 단독 AUC"] for v in E}, "군": {}}
def mat(v, g, lam):
    d = collections.defaultdict(lambda: np.zeros(len(K)))
    for r in P[v]:
        if r["군"] == g and r["λ"] == lam: d[r["성분"]] += np.array([r[k] for k in K], float)
    return d
def met(m): return np.array([m[1] / m[0], m[3] / m[2], m[4] / (m[5] / 60), m[6]])
for g in E["32b"]["군"]:
    la, lb = E["32b"]["군"][g]["자기 λ*"], E["small"]["군"][g]["자기 λ*"]
    A, Bm = mat("32b", g, str(la)), mat("small", g, str(lb)); C = sorted(set(A) & set(Bm))
    a = np.array([A[c] for c in C]); b = np.array([Bm[c] for c in C]); d = met(b.sum(0)) - met(a.sum(0))
    rng = np.random.default_rng(20261116); bs = []
    for _ in range(10000):
        i = rng.integers(0, len(C), len(C)); bs.append(met(b[i].sum(0)) - met(a[i].sum(0)))
    bs = np.array(bs); lo, hi = np.quantile(bs, .025, 0), np.quantile(bs, .975, 0)
    out["군"][g] = {"자기 λ*": [la, lb], "성분": len(C), "32B": met(a.sum(0))[:3].tolist(), "2.4B": met(b.sum(0))[:3].tolist(), "응답": [int(a[:, 6].sum()), int(b[:, 6].sum())],
                   "차 U1.5 %p": [d[0] * 100, lo[0] * 100, hi[0] * 100], "차 R1 %p": [d[1] * 100, lo[1] * 100, hi[1] * 100], "차 R2/h": [d[2], lo[2], hi[2]]}
json.dump(out, open("l2_compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out["LLM 단독 AUC"], ensure_ascii=False))
for g, v in out["군"].items(): print(g, "λ*", v["자기 λ*"], "U", [round(x * 100, 2) for x in (v["32B"][0], v["2.4B"][0])], "R1", [round(x * 100, 2) for x in (v["32B"][1], v["2.4B"][1])], "R2", [round(x, 2) for x in (v["32B"][2], v["2.4B"][2])], "dU", [round(x, 2) for x in v["차 U1.5 %p"]], "응답", v["응답"])
