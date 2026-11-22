# -*- coding: utf-8 -*-
"""confirm_report31 — 71631 전이 측정의 게시용 요약.
전이 통계는 **지표 · 보조 구간 보고**다. 71558 H1/H2 를 다시 검정하는 확증 가족이 아니므로, 공통 통계 코드(confirm_stats · 독립 재구현 통계)가 쓰는
H1/H2 판정 칸은 게시 산출(stats31.json · report31.json)에 옮기지 않는다(원본은 단계 폴더에 남고 stages.json 의 단계 identity 로 결속).
사용: python3 -I confirm_report31.py <prep 폴더> <part> <onprep31.pkl.json> <계수 폴더(score31)> <통계 폴더(stats31)> <recal json> <출력 폴더>
  출력: stats31.json(계수표마다 정책 지표 · F−X 대비 · 교차 대조 결과) · report31.json(자료 깔때기 · 평가 가능성(양의 창 · 평가 창 없음 목록 · 범위 한계) · 판 통계 · 재보정 θ · 판 × 해석 요약)."""
import sys, os, json, hashlib, collections
PREP, PART, ONI, CD, SD, RECAL, OD = sys.argv[1:8]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def jr(p): return json.load(open(p, encoding="utf-8"))
def stop(m): print("REPORT31STOP", m, flush=True); sys.exit(2)
SCOPE = "71631 전이 측정 · 지표와 보조 구간 보고(측정 보조) · 71558 H1/H2 재검정 아님 · 새 확증 가족 아님 · 원 θ 판독(제1)의 실패를 재보정 θ 판독(제2)으로 대체하지 않음"
os.makedirs(OD, exist_ok=True)
for f in ("stats31.json", "report31.json"):
    if os.path.exists(f"{OD}/{f}"): stop(f"출력이 이미 있음 {f}")
IDX = jr(f"{CD}/counts31_index.json"); ON = jr(ONI); RC = jr(RECAL)
if IDX["recal"] != fsha(RECAL): stop("계수 index 의 recal sha ≠ 동결 recal")
# ── 자료 깔때기(prep 산출에서 다시 셈 · 판정 아님) ──
P = jr(f"{PREP}/pieces_{PART}.json"); A = jr(f"{PREP}/audio_{PART}.json"); CH = jr(f"{PREP}/chcheck_{PART}.json")
ev = collections.Counter(); bc = 0
for l in open(f"{PREP}/events_{PART}.v2.jsonl", encoding="utf-8"):
    if not l.strip(): continue
    r = json.loads(l); ev[f"{r['kind']} · {r['label']}"] += 1; bc += int(bool(r.get("맞장구 의심")))
funnel = {"조각": len(P), "음성 변환": len(A["파일"]), "음성 없음": len(A["없음"]), "음성 초 합": round(sum(v["초"] for v in A["파일"].values()), 3),
          "채널 0 = Speaker1 점검 통과(기록만)": sum(1 for v in CH.values() if v["화자1 구간 ch0/ch1"] > 1 and v["화자2 구간 ch1/ch0"] > 1),
          "사건 v2(종류 · 표지)": dict(sorted(ev.items())), "맞장구 의심 shift": bc}
# ── 계수표마다 통계 요약 ──
S31 = {}; rows = []
for r in IDX["계수표"]:
    fn = r["파일"]; stem = fn[:-5]; d = f"{SD}/{stem}"
    if fsha(f"{CD}/{fn}") != r["sha256"]: stop(f"계수표 sha ≠ index {fn}")
    cl, bx, cx = jr(f"{d}/stats_main.json"), f"{d}/stats_indep.json", jr(f"{d}/stats_cross.json")
    if cl["입력 sha256"] != r["sha256"]: stop(f"통계 입력 sha ≠ 계수표 {fn}")
    if cx.get("통과") is not True or cx.get("다른 칸") != 0 or not cx.get("비교 칸"): stop(f"두 통계 구현이 다름 {fn}")
    S31[fn] = {"판": r["판"], "판독": r["판독"], "계수표 sha256": r["sha256"], "성분": cl["성분"], "재표집": cl["재표집"], "상수": cl["상수"],
               "정책": cl["정책"], "대비(F−X · 보정 없는 측정 보조)": cl["대비"], "주 통계 script sha256": cl["script sha256"],
               "독립 통계 출력 sha256": fsha(bx), "교차 대조": {"비교 칸": cx["비교 칸"], "다른 칸": cx["다른 칸"], "통과": cx["통과"]}}
    CP = jr(f"{CD}/{fn}")["policies"]
    rows.append({"파일": fn, "판": r["판"], "판독": r["판독"],
                 "정책": {k: {"λ": CP[k]["lambda"], "θ": CP[k]["theta"], "창 안 응답 수": r["정책 meta"][k]["창 안 응답 수"], "응답(창 밖 포함)": r["정책 meta"][k]["응답(창 밖 포함)"],
                              "합계": r["합계"][k], "위험 gate(관측 · 참조 상한)": cl["정책"][k]["위험 gate"],
                              "지표(표시 점추정)": {m: v["점추정(표시)"] for m, v in cl["정책"][k]["지표"].items()}} for k in ("F", "G", "B")},
                 "대비 U1.5(표시)": {c: {kk: v["U1.5"][kk] for kk in ("점추정(표시)", "CI95(표시)", "상태")} for c, v in cl["대비"].items()}})
json.dump({"schema": "r1-transfer-stats-1", "범위": SCOPE, "계수표": S31}, open(f"{OD}/stats31.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
AV = ON.get("평가 가능성")                                                     # 입력/보존 · 평가 가능성 · 정책 결과 · 범위 한계를 가른다
if not isinstance(AV, dict) or AV.get("입력 조각") != len(P) or AV["양의 평가 창 조각"] + AV["평가 창 없음 조각"] != AV["입력 조각"] or len(AV["평가 창 없음 목록"]) != AV["평가 창 없음 조각"]: stop("onprep31 평가 가능성 기록")
funnel["양의 평가 창 조각"] = AV["양의 평가 창 조각"]; funnel["평가 창 없음 조각"] = AV["평가 창 없음 조각"]
rep = {"schema": "r1-transfer-report-1", "범위": SCOPE, "part": PART, "자료 깔때기": funnel, "평가 가능성": AV, "판 통계(onprep31)": ON["판"],
       "onprep31": {"script": ON["script"], "w71631_eval": ON["w71631_eval"], "치환 뒤 sha256": ON["치환"]["치환 뒤 sha256"], "출력 sha256": ON["출력 sha256"]},
       "재보정(71631 탐색 · 확인 전 동결)": {"recal sha256": fsha(RECAL), "반분 sha256": RC["반분 sha256"],
                                       "정책": {k: {"λ*": v["λ*"], "θ": v["θ"], "원 θ(71517 최종 cal)": v["원 θ(71517 최종 cal)"]} for k, v in RC["정책"].items()}},
       "판 × 판독": rows}
json.dump(rep, open(f"{OD}/report31.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("REPORT31DONE", json.dumps([[x["판"][:6], x["판독"][:6], {k: v["합계"]["sa1.5"] for k, v in x["정책"].items()}] for x in rows], ensure_ascii=False), flush=True)
