# -*- coding: utf-8 -*-
"""stats_cross — 같은 계수표 bytes 에 대한 confirm_stats 출력과 독립 재구현 통계 출력의 교차 대조(fail-closed).
연산 순서를 맞췄으므로(R₂ = speech × 60 / min · 표시 구간 = 표본 × 100 뒤 백분위) **모든 비교 칸은 완전 일치**여야 한다. 허용 오차 · 일괄 무시 없음.
비교: 입력 sha · index sha · 성분 수 · 정책 키 · 정책별 원 계수 · 정책 지표 5개의 점추정(원단위) · 유효 draw · 상태 · 원단위 하한/상한 · 위험 gate ·
      대비(F−X) 지표 5개의 표시 점추정 · 표시 CI95 · 원단위 하한 · 유효 draw · 상태 · H1 · H2 판정 상태와 주 하한. 하나라도 다르면 종료 1(실행기는 멈춘다).
사용: python -I stats_cross.py <confirm_stats.json> <stats_indep.json> <출력 json>"""
import sys, json
Cl, Cx = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
ST = {"판정": "판독 가능"}
diff = []; n_cmp = 0
def eq(where, a, b):
    global n_cmp; n_cmp += 1
    if a != b: diff.append({"위치": where, "confirm_stats": a, "독립 구현": b})
eq("입력 sha", Cl["입력 sha256"], Cx.get("input_sha256")); eq("index sha", Cl["재표집"]["index sha256"], Cx["bootstrap"].get("one_shared_index_sha256"))
eq("성분 수", Cl["성분"], Cx.get("component_count")); eq("정책 키", sorted(Cl["정책"]), sorted(Cx["policies"])); eq("대비 키", sorted(Cl["대비"]), sorted(Cx["contrasts"]))
for k, p in Cl["정책"].items():
    x = Cx["policies"].get(k, {})
    eq(f"{k}/원 계수", p["원 계수"], x.get("totals")); eq(f"{k}/위험 gate", p["위험 gate"], x.get("risk_gate"))
    for m, r in p["지표"].items():
        xm = x.get("metrics", {}).get(m, {}); u = xm.get("uncertainty", {})
        eq(f"{k}/{m}/점추정", r["점추정(원단위)"], xm.get("value")); eq(f"{k}/{m}/상태", ST.get(r["상태"], r["상태"]), u.get("status"))
        eq(f"{k}/{m}/유효 draw", r["유효 draw"], u.get("draws_valid"))
        if r["상태"] == "판정": eq(f"{k}/{m}/하한", r["하한 97.5(원단위)"], u.get("lower975")); eq(f"{k}/{m}/상한", r["상한 97.5(원단위)"], u.get("upper975"))
for name, c in Cl["대비"].items():
    xm = Cx["contrasts"].get(name, {}).get("metrics", {})
    for m, r in c.items():
        x = xm.get(m, {})
        eq(f"{name}/{m}/상태", ST.get(r["상태"], r["상태"]), x.get("status")); eq(f"{name}/{m}/유효 draw", r["유효 draw"], x.get("draws_valid"))
        eq(f"{name}/{m}/표시 점추정", r["점추정(표시)"], x.get("point"))
        if r["상태"] == "판정":
            eq(f"{name}/{m}/표시 CI95", r["CI95(표시)"], x.get("CI95")); eq(f"{name}/{m}/원단위 하한", r["하한 97.5(원단위)"], x.get("lower_probability_or_rate"))
H = Cx["hypotheses"]
eq("H1 판정 상태", Cl["H1"]["판독"], H["H1"]["status"]); eq("H2 판정 상태", Cl["H2"]["판독"], H["H2"]["status"])
eq("H1 하한", Cl["H1"]["F−B U1.5 하한(원단위)"], H["H1"].get("lower_probability")); eq("H2 하한", Cl["H2"]["F−G U1.5 하한(원단위)"], H["H2"].get("lower_probability"))
rep = {"비교 칸": n_cmp, "다른 칸": len(diff), "차": diff[:200], "통과": not diff}
json.dump(rep, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("STATSCROSS", "통과" if not diff else "실패", n_cmp, "칸 중 다름", len(diff), flush=True); sys.exit(0 if not diff else 1)
