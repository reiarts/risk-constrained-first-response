# -*- coding: utf-8 -*-
"""fdtx_perall — 1차 pkl 의 outer 성분별 원 계수를 λ 7개 모두 꺼낸다(X_G 계산 입력 · 계산 없음).
사용(phd-vap1-snap · /out = online · /s = 산출): python3 -I fdtx_perall.py → /s/perall.jsonl · /s/perall.meta.json
검사: 각 λ 의 합친 U(소수 5자리 반올림)가 runs.jsonl 요약 U1.5@λ 와 같음 · 중복 키 없음."""
import json, pickle, hashlib
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
NAMES = {"F8": "E3:F8[k=1,m=0.7]", "F16": "E3:F16[k=1,m=0.7]", "GBDT": "E3:GBDT[k=1,m=0.7]"}
CNT = ("s", "sa1.5", "h", "hi", "speech", "min", "fires")
runs = [json.loads(l) for l in open("/out/fdtx/runs.jsonl", encoding="utf-8") if l.strip()]
rows, meta, seen = [], {"runs sha256": sha("/out/fdtx/runs.jsonl"), "모형": {}}, set()
for tag, nm in NAMES.items():
    p = f"/out/fdtx/runs/{nm.replace(':', '_')}.pkl"; R = pickle.load(open(p, "rb")); assert R["name"] == nm
    good = [x for x in runs if x.get("name") == nm and "실패" not in x]; assert good, nm
    for lam, cc in R["PER"].items():
        U = sum(v["sa1.5"] for v in cc.values()) / sum(v["s"] for v in cc.values())
        assert all(abs(x["U1.5@λ"][str(lam)] - round(U, 5)) < 1e-12 for x in good), (nm, lam)  # 요약은 소수 5자리 반올림 저장
        for c, v in cc.items():
            k = (tag, str(lam), str(c)); assert k not in seen, k; seen.add(k)
            rows.append({"model": tag, "lambda_": str(lam), "component": str(c), **{q: float(v[q]) for q in CNT}})
    meta["모형"][tag] = {"이름": nm, "pkl sha256": sha(p), "자기 λ*(10평가)": R.get("자기 λ*")}
open("/s/perall.jsonl", "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
meta["sha256"] = sha("/s/perall.jsonl"); json.dump(meta, open("/s/perall.meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("FDTXPERALL", len(rows))
