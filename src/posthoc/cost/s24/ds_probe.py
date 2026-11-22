"""조각 목록(인자 파일 · 줄마다 조각 이름)이 실시간 산출 폴더(cal · dev · dev_fixed · h2run)의 어느 ds.jsonl 에 있는지 세고, ds.jsonl 행의 키 구성을 보여 준다."""
import json, sys
O = "/srv/phd_exp/mv/recheck/online"
P = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
where = {}
for d in ("cal", "dev", "dev_fixed", "h2run"):
    try:
        for l in open(f"{O}/{d}/ds.jsonl", encoding="utf-8"):
            r = json.loads(l); where.setdefault(r["piece"], []).append(d)
            if d == "cal" and "keys" not in where: where["keys"] = [(k, type(v).__name__, (len(v) if isinstance(v, (list, dict, str)) else v)) for k, v in r.items()]
    except FileNotFoundError: pass
cov = {}
for p in P:
    k = ",".join(where.get(p, ["없음"])); cov[k] = cov.get(k, 0) + 1
print("KEYS", where["keys"]); print("COVER", cov)
r = next(json.loads(l) for l in open(f"{O}/cal/ds.jsonl", encoding="utf-8"))
for k, v in r.items():
    if isinstance(v, list) and v and k != "chunk_end": print(k, str(v[:3])[:300])
    if isinstance(v, dict): print(k, str(list(v.items())[:2])[:300])
