"""개발 전용(71517 리허설): 동결 정책표 사본에 B · G · L2(@0.7) · L2m(@0.7) 의 VAP 8비트 판을 더한다.
같은 head · 같은 λ · 같은 θ · 같은 시간 규칙이고 VAP 만 경량판(onprep_q8)이다. F@q8 은 원래 표에 있다. 원 동결 표는 건드리지 않는다(사본만 씀).
사용: python3 -I add_q8.py <원 policies.json> <출력 json>"""
import json, sys, copy
src, out = sys.argv[1:3]; R = json.load(open(src, encoding="utf-8")); P = {p["키"]: p for p in R["정책"]}
for k in ("B", "G", "L2@0.7", "L2m@0.7"):
    q = copy.deepcopy(P[k]); q["키"] = f"{k}@q8"; q["VAP"] = "q8"; q["역할"] = "개발 측정(VAP Linear 8비트 · head · λ · θ 고정 · 등록 밖)"; R["정책"].append(q)
json.dump(R, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("ADDQ8", [p["키"] for p in R["정책"] if p.get("VAP") == "q8"])
