"""L2@3B(Llama) · L2@32B · L2@2.4B 대비(SPEC-LLAMA3B) — 같은 사본 l2_fold_small · 군마다 각자의 자기 λ* 와 공통 λ=0.5 에서 outer 성분 계수 ·
성분 대응 재표집 B 10,000 · seed 20261117 · ratio-of-sums. 대비: 3B−32B · 3B−2.4B · (검산) 2.4B−32B. 여러 대비의 주변 구간 · 동시 확증 아님.
사용: python -I l2_compare3.py <l2f_32b 폴더> <l2f_small 폴더> <l2f_llama 폴더> <out.json>"""
import json, sys, collections
import numpy as np
D = dict(zip(("32B", "2.4B", "3B"), sys.argv[1:4])); OUT = sys.argv[4]
E = {v: json.load(open(f"{p}/eval.json", encoding="utf-8")) for v, p in D.items()}
P = {v: [json.loads(l) for l in open(f"{p}/per.jsonl", encoding="utf-8")] for v, p in D.items()}
K = ("s", "sa1.5", "h", "hi", "speech", "min", "fires")
def mat(v, g, lam):
    d = collections.defaultdict(lambda: np.zeros(len(K)))
    for r in P[v]:
        if r["군"] == g and str(r["λ"]) == str(lam): d[r["성분"]] += np.array([r[k] for k in K], float)
    return d
def met(m): return np.array([m[1] / m[0], m[3] / m[2], m[4] / (m[5] / 60), m[6]])
out = {"LLM 단독 AUC": {v: E[v].get("LLM 단독 AUC") for v in E}, "군": {}}
for g in E["32B"]["군"]:
    row = {}
    for mode in ("자기 λ*", "공통 λ=0.5"):
        lam = {v: (E[v]["군"][g]["자기 λ*"] if mode == "자기 λ*" else 0.5) for v in E}
        M = {v: mat(v, g, lam[v]) for v in E}; C = sorted(set.intersection(*[set(M[v]) for v in E]))
        A = {v: np.array([M[v][c] for c in C]) for v in E}
        r = {"λ": lam, "성분": len(C), **{v: {"U1.5": met(A[v].sum(0))[0], "R1": met(A[v].sum(0))[1], "R2/h": met(A[v].sum(0))[2], "응답": int(A[v][:, 6].sum()),
                                             "성공 / 분모": [int(A[v][:, 1].sum()), int(A[v][:, 0].sum())]} for v in E}}
        rng = np.random.default_rng(20261117); idx = [rng.integers(0, len(C), len(C)) for _ in range(10000)]
        for a, b in (("3B", "32B"), ("3B", "2.4B"), ("2.4B", "32B")):
            d = met(A[a].sum(0)) - met(A[b].sum(0)); bs = np.array([met(A[a][i].sum(0)) - met(A[b][i].sum(0)) for i in idx])
            lo, hi = np.quantile(bs, .025, 0), np.quantile(bs, .975, 0)
            r[f"{a}−{b}"] = {"U1.5 %p": [d[0] * 100, lo[0] * 100, hi[0] * 100], "R1 %p": [d[1] * 100, lo[1] * 100, hi[1] * 100], "R2/h": [d[2], lo[2], hi[2]]}
        row[mode] = r
    out["군"][g] = row
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("AUC", json.dumps(out["LLM 단독 AUC"], ensure_ascii=False))
for g, row in out["군"].items():
    for mode, r in row.items():
        print(g, mode, {v: (round(r[v]["U1.5"] * 100, 2), round(r[v]["R1"] * 100, 2), round(r[v]["R2/h"], 2), r[v]["응답"]) for v in ("32B", "2.4B", "3B")},
              {k: [round(x, 2) for x in r[k]["U1.5 %p"]] for k in ("3B−32B", "3B−2.4B", "2.4B−32B")})
