"""8비트 판 − 원판 대비(개발 71517 리허설 31성분 · 성분 대응 재표집 B 10000 · seed 20261110 · ratio-of-sums · R1-LIGHT-VAP8-PLAN 과 같은 식)."""
import json, numpy as np
C = json.load(open("confirm_counts.json", encoding="utf-8")); P = C["policies"]; comps = sorted(C["components"]) if isinstance(C["components"], list) else sorted(C["components"])
def M(k): return np.array([[P[k]["counts"][c][x] for x in ("s", "sa1.5", "h", "hi", "speech", "min", "fires")] for c in comps], float)
def met(m, i=None):
    s = m.sum(0) if i is None else m[i].sum(0); return np.array([s[1] / s[0], s[3] / s[2], s[4] / (s[5] / 60)])
out = {}
for k in ("F", "B", "G", "L2@0.7", "L2m@0.7"):
    o, q = M(k), M(f"{k}@q8"); d = met(q) - met(o); rng = np.random.default_rng(20261110); bs = []
    for _ in range(10000):
        i = rng.integers(0, len(comps), len(comps)); bs.append(met(q, i) - met(o, i))
    bs = np.array(bs); lo, hi = np.quantile(bs, .025, 0), np.quantile(bs, .975, 0)
    out[k] = {"원판": met(o).tolist(), "8비트": met(q).tolist(), "응답": [int(o[:, 6].sum()), int(q[:, 6].sum())], "U1.5 분자": [int(o[:, 1].sum()), int(q[:, 1].sum()), int(o[:, 0].sum())],
              "차": {"U1.5 %p": [d[0] * 100, lo[0] * 100, hi[0] * 100], "R1 %p": [d[1] * 100, lo[1] * 100, hi[1] * 100], "R2/h": [d[2], lo[2], hi[2]]}}
json.dump({"성분": len(comps), "결과": out}, open("q8_diff.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, v["U1.5 분자"], v["응답"], {a: [round(x, 2) for x in b] for a, b in v["차"].items()})
