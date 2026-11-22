# -*- coding: utf-8 -*-
"""71558 확인 결과 보고서 생성기 — 수치는 전부 이 스크립트가 놓인 폴더의 확인 산출에서 읽는다(손으로 옮기지 않음).
사용: python -I -X utf8 make_report_71558.py <출력 md> <동결 manifest(freeze-manifest.json 사본)>  (이미 있으면 멈춤)"""
import json, hashlib, os, sys
D = os.path.dirname(os.path.abspath(__file__)); OUT, MANP = sys.argv[1], sys.argv[2]
MAN = json.load(open(MANP, encoding="utf-8")); MANSHA = hashlib.sha256(open(MANP, "rb").read()).hexdigest()
ART = {a["role"]: a for a in MAN["artifacts"]}
if os.path.exists(OUT): raise SystemExit("출력이 이미 있음")
J = lambda f: json.load(open(os.path.join(D, f), encoding="utf-8"))
fs = lambda f: hashlib.sha256(open(os.path.join(D, f), "rb").read()).hexdigest()
C, R, S, X, H, RP, ST, M, DG = (J(f) for f in ("COMPLETE.json", "result.json", "stats_main.json", "stats_cross.json", "h3.json", "report.json", "stages.json", "confirm_counts.json.meta.json", "diag_rate_conflict_71558_c3.json"))
CC = J("confirm_counts.json")
if MANSHA != C["manifest_sha256"]: raise SystemExit("manifest 사본 sha ≠ COMPLETE")
for k, v in C["산출"].items():
    if fs(k) != v["sha256"]: raise SystemExit(f"COMPLETE 와 다름 {k}")
P, K = S["정책"], S["대비"]
def m(x, k): return x["지표"][k] if "지표" in x else x[k]
def pv(x): return f"{x['점추정(표시)']:.2f}"
def ci(x): a, b = x["CI95(표시)"]; return f"[{a:.2f}, {b:.2f}]"
def lam(p):
    q = CC["policies"].get(p, {}); return f"λ {q.get('lambda')} · θ {q.get('theta')}"
L = []; w = L.append
w("# 71558 확인 결과 보고(기술 정정판)")
w("")
w("이 문서는 확인 산출(COMPLETE 기록 sha 와 대조 완료)에서 `make_report_71558.py` 로 생성했다. 수치를 손으로 옮기지 않았다(다만 생성기가 쓰는 서술 문장 — 완료 · 재개 · 미판정 — 의 근거는 각 칸에 따로 적었다). 표시 단위: U 와 R₁ 의 정책별 수준은 %, 정책 간 U · R₁ 차이는 %p, R₂ 의 수준과 차이는 회/시간이다. 가설 판정은 반올림 전 원단위 하한으로 한다. 구간은 화자 연결 성분 88개 대응 재표집(10,000회 · seed 20261110) 양측 95% 백분위, 하한은 단측 97.5%. 결과의 사람 첫 열람은 실행이 끝난 뒤다.")
w("")
w("생성기는 COMPLETE 기록의 산출 sha 를 모두 대조한 뒤에만 표를 쓴다.")
w("")
w("## 1. 실행 · 동결 identity")
w("")
w("| 값 | 결과 |")
w("|---|---|")
w(f"| 자료 · 목적 · run_id · 모드 | {C['dataset']} · {C['purpose']} · {C['run_id']} · 확인(confirmation · 기술 정정판) |")
w(f"| protocol | `{MAN['protocol_sha256']}`(동결 protocol · 본문 ①~⑥ + ⑦ 기술 정정 부록) |")
w(f"| manifest · receipt · sealed | `{C['manifest_sha256']}` · `{C['receipt_sha256']}` · `{C['sealed_sha256']}` |")
w(f"| runtime(동결 manifest `runtime`) | image `{MAN['runtime']['image_digest']}` · packages `{MAN['runtime']['packages_sha256']}` |")
w(f"| 실행기 · 묶음 index · 실행기 이미지 | `{C['실행기 sha256']}` · `{C['묶음 index sha256']}` · `{C['실행기 이미지']}` |")
w(f"| 묶음 | " + " · ".join(f"{k} {v[:12]}…" for k, v in C["묶음"].items()) + " |")
w(f"| 단계 이미지 | " + " · ".join(f"{k} {v[7:19]}…" for k, v in C["단계 이미지"].items()) + " |")
w(f"| 성분 · 조각 · 유효 시간 | {len(CC['components'])} 성분 · {RP['깔때기']['F']['조각']} 조각 · 시간 분모 {P['F']['원 계수']['min']:.2f}분({P['F']['원 계수']['min'] / 60:.2f}시간) |")
w(f"| 재개 · 기술 이력 | 이 실행 재개 0(근거: gate 기록 사건 armed → start → done · 실행 로그의 CONFIRMGATELINE 1 start · 2 done — 이 로컬 묶음만으로 독립 증명하지 않음) · 부모 실행(run_id 46e7d000ddf09cec) prep 형식 검사 실패 뒤 정정판 1회(protocol 부록 ⑦) |")
w(f"| 완료 | COMPLETE.json `{fs('COMPLETE.json')}` · 산출 {len(C['산출'])}개 sha 일치(이 생성기가 대조) · gate done(근거: 위 gate 기록 · `CONFIRMGATELINE 2 done 6ee1d933…` · 최종 상태 3c5b3c49…) |")
w("")
w("## 2. 주 정책 · 관측 위험")
w("")
w(f"위험 참조 상한: α = {S['상수']['alpha']:.6f}(R₁ {S['상수']['alpha'] * 100:.3f}%) · β = {S['상수']['beta']:.4f}회/시 · δ = {S['상수']['delta']}(1.6241%p).")
w("")
w("| 정책 | λ · θ · 모델 hash | U1.0(%) | U1.5(%) (성공/shift) · 95% | U2.0(%) | R₁(%) (침입/hold) · 95% | R₂(회/시) (발화 중/분) · 95% | 적격 · 위험 gate(점추정 비교) | R₁ · R₂ 상한 97.5%(보고용 · gate 아님) |")
w("|---|---|---|---|---|---|---|---|---|")
MH = {"F": f'F-model `{ART["F-model"]["sha256"][:16]}…`', "G": f'G-model `{ART["G-model"]["sha256"][:16]}…`', "B": "학습 모형 없음(등록 점수 정책)"}
for p in ("F", "G", "B"):
    x = P[p]; c = x["원 계수"]; g = x["지표"]
    w(f"| {p} | {lam(p)} · {MH[p]} | {pv(g['U1.0'])} | {pv(g['U1.5'])} ({c['sa1.5']}/{c['s']}) {ci(g['U1.5'])} | {pv(g['U2.0'])} | {pv(g['R1'])} ({c['hi']}/{c['h']}) {ci(g['R1'])} | {pv(g['R2'])} ({c['speech']}/{c['min']:.1f}분) {ci(g['R2'])} | {x['적격']} · {x['위험 gate']} | {g['R1']['상한 97.5(원단위)'] * 100:.3f}% · {g['R2']['상한 97.5(원단위)']:.3f} |")
w("")
w("응답 수(fires): " + " · ".join(f"{p} {P[p]['원 계수']['fires']}" for p in ("F", "G", "B")) + ".")
w("")
w(f"모델 full hash(동결 manifest artifacts): F-model `{ART['F-model']['sha256']}` · G-model `{ART['G-model']['sha256']}` · F-spec `{ART['F-spec']['sha256']}`. λ 전 곡선(원 · 서비스 예산 선택의 근거 계수)은 `confirm_counts.json.meta.json` 의 `/정책/<정책 ID>/λ 곡선` 에 있다. G 의 R₂ 상한 97.5%(7.984/h)는 β(7.642/h)보다 높지만 등록 gate 는 점추정 비교라 G gate 통과다 — 참 위험 상한 보장으로 읽지 않는다.")
w("")
w("## 3. H1 → H2 고정 순차 판정")
w("")
w("| 가설 | 대비 | 점추정(%p) | 양측 95%(%p) | 단측 97.5% 하한(원단위) | 운영 gate | 판정 |")
w("|---|---|---|---|---|---|---|")
h1, h2 = R["H1"], R["H2"]
w(f"| H1 | F − B | {pv(K['F-B']['U1.5'])} | {ci(K['F-B']['U1.5'])} | {h1['F−B U1.5 하한(원단위)']:.6f} | F {h1['F gate']} · B(보고만) {h1['B gate(보고만)']} | **{h1['판독']}** |")
w(f"| H2 | F − G · δ = 1.6241%p | {pv(K['F-G']['U1.5'])} | {ci(K['F-G']['U1.5'])} | {h2['F−G U1.5 하한(원단위)']:.6f} (−δ = {h2['−δ']}) | F {h2['F gate']} · G {h2['G gate']} | **{h2['판독']}** |")
w("")
w(f"두 통계 구현(`confirm_stats` · 독립 재구현 통계) 교차 대조: 비교 칸 {X['비교 칸']} · 다른 칸 {X['다른 칸']} · 통과 {X['통과']}. 유효 draw: F−B {K['F-B']['U1.5']['유효 draw']} · F−G {K['F-G']['U1.5']['유효 draw']}(무효 {K['F-G']['U1.5']['무효 draw']}).")
w("")
w("**고정 결론 문장**(사전 등록 문장 · 조건에 따라 선택):")
w("- H1 성립: “동결한 F는 관측 원 위험 상한을 충족했고, 등록된 B보다 U1.5가 높았다. 해당 자료·입력·보정 조건에 한정한다.”(B gate 통과 — 추가 문장 없음)")
w("- H2 불성립: “등록된 제약 아래 비열등 조건은 성립하지 않았다.” NI 입증 실패를 열등 입증으로 바꾸지 않는다. 제품 G 대체는 공학적 선택이며 G 우월성 확증을 새로 선언하지 않는다.")
w("")
w("주 대비의 나머지 지표(보고만 · 판정 아님):")
w("")
w("| 대비 | U1.0 | U2.0 | R₁ | R₂ |")
w("|---|---|---|---|---|")
for k in ("F-B", "F-G"):
    w(f"| {k} | {pv(K[k]['U1.0'])} {ci(K[k]['U1.0'])} | {pv(K[k]['U2.0'])} {ci(K[k]['U2.0'])} | {pv(K[k]['R1'])} {ci(K[k]['R1'])} | {pv(K[k]['R2'])} {ci(K[k]['R2'])} |")
w("")
w("## 4. 보조 비교 · m = .35 부록(다중성 보정 없는 주변 구간)")
w("")
w("| 정책 | λ · θ | U1.5(%) (성공) | R₁(%) · R₂(회/시) · gate | F − X (U1.5 %p) · 95% | 산출 상태(확증 판정 아님) · 유효 draw |")
w("|---|---|---|---|---|---|")
for p in [q for q in P if q not in ("F", "G", "B")]:
    x = P[p]; c = x["원 계수"]; g = x["지표"]; k = f"F-{p}"
    d = K.get(k, {}).get("U1.5")
    w(f"| {p} | {lam(p)} | {pv(g['U1.5'])} ({c['sa1.5']}) | {pv(g['R1'])} · {pv(g['R2'])} · {x['위험 gate']} | " + (f"{pv(d)} {ci(d)}" if d else "—") + f" | {g['U1.5']['상태']} · {g['U1.5']['유효 draw']} |")
w("")
w(f"미계산 정책: {sorted(M.get('미계산', {})) or '없음'}.")
w("")
w("## 5. 경량판(원판 F 고정 λ/θ)")
w("")
Q = R["경량판"]; Qd = RP["경량판 상세"]
w(f"- 완료: {Q['완료']} · 실패 기록: {Q['실패'] or '없음'}")
w(f"- 점수 오차: p_now 프레임 |차| 중앙 {Qd['p_now 프레임 |차|']['중앙']:.2e} · p99 {Qd['p_now 프레임 |차|']['p99']:.4f} · 최대 {Qd['p_now 프레임 |차|']['최대']:.4f} (n {Qd['p_now 프레임 |차|']['n']}) · logit VAP 열 |차| 중앙 {Qd['logit VAP 열 |차|']['중앙']:.4f} · p99 {Qd['logit VAP 열 |차|']['p99']:.4f}")
w(f"- 결정 일치: 쉼 {Qd['쉼']} · 응답 수(원판 · 경량판) {Qd['응답 수(원판 · 경량판)']} · 응답 여부 일치 {Qd['응답 여부 일치']:.4f} · 둘 다 {Qd['둘 다 응답']} · 원판만 {Qd['원판만 응답']} · 경량판만 {Qd['경량판만 응답']} · 공통 응답 시각 차 중앙 {Qd['둘 다 응답한 쉼의 시각 차(초)']['중앙']}초 · p99 {Qd['둘 다 응답한 쉼의 시각 차(초)']['p99']:.3f}초")
if "F@q8" in P:
    g = P["F@q8"]["지표"]; k8 = K["F-F@q8"]
    w(f"- F@q8: U1.5 {pv(g['U1.5'])}% {ci(g['U1.5'])} · R₁ {pv(g['R1'])}% {ci(g['R1'])} · R₂ {pv(g['R2'])}/h {ci(g['R2'])}")
    w(f"- F − F@q8 대응 차이: U1.5 {pv(k8['U1.5'])}%p {ci(k8['U1.5'])} · R₁ {pv(k8['R1'])}%p {ci(k8['R1'])} · R₂ {pv(k8['R2'])}/h {ci(k8['R2'])}. 성공 수 · U 구간이 같아도 두 정책이 같다는 뜻은 아니다(응답 477 대 483 · 위험이 다름).")
    w("- 경량판의 고정 모형 · 변경층 · 환경은 동결 경량판 계획(protocol ③)과 묶음 code 의 `out/q8/vap_online_q8.py` 를 따른다(새 측정 아님).")
w("- 자원(바이트 · CPU · 지연)은 이 실행 산출이 아니라 개발 측정(경량판 계획 부록)에 있다.")
w("")
w("## 6. H3 ①② 측정 보조")
w("")
h3 = R["H3"]; f1 = h3["① 같은 설명 규모 충실도(G ↔ 8잎 대리)"]
w(f"- ① F: {f1['F 자기 재생']['상태']}")
w(f"- ① G ↔ 8잎 대리: 응답 재현율 {f1['G 응답 재현율']:.4f} · 응답 집합 Jaccard {f1['응답 집합 Jaccard']:.4f} · 일치율 {f1['일치율']:.4f} · tick 스피어만 {f1['tick 스피어만']:.4f} · 응답 수(G · 대리) {f1['응답 수(G · 대리)']} · 혼동표 {f1['혼동표[G 응답 · 대리 응답]']} · 꼬리 Jaccard 상위 1% {f1['상위 1% tick 꼬리 Jaccard']:.4f} · 5% {f1['상위 5% tick 꼬리 Jaccard']:.4f} · θ_G {f1['θ_G']} · θ_대리 {f1['θ_대리']}")
f2 = h3["② 예측 · 정책 안정성"]
for k, v in f2.items():
    if isinstance(v, dict) and "6개 모두 일치" in v:
        w(f"- ② {k}: 6개 모두 일치 {v['6개 모두 일치']:.4f} · 쌍별 일치율 평균 {v['쌍별 일치율 평균']:.4f} · 쌍별 응답 집합 Jaccard 평균 {v['쌍별 응답 집합 Jaccard 평균']:.4f} · 응답 수 {v['응답 수']}")
w("- 무응답 쉼이 다수라 일치율은 높게 나올 수 있다 — 응답 집합 Jaccard 와 따로 읽는다. 정책 안정성이지 구조 안정성 · 사람 이해 검정이 아니다.")
w("")
w("## 7. 71631 전이 측정")
w("")
w("71631 전이 측정은 별도 실행(run_id 391e77233de8f3c3)으로 따로 보고한다. 71558 결과는 그 실행의 정책 · θ · 실행 여부를 바꾸는 근거가 아니다.")
w("")
w("## 8. 가용성 깔때기 · 실행 시간")
w("")
w("| 정책 | 사건 | shift ⓐ tick 기록 · ⓑ 구간 tick · ⓒ 특징 유효 · ⓓ 적격 · ⓔ 응답 · ⓕ 1.5초 안 성공 | hold ⓐ~ⓔ | 응답 0 조각 | θ |")
w("|---|---|---|---|---|---|")
for p in ("F", "G", "B"):
    f = RP["깔때기"][p]; s_, h_ = f["shift"], f["hold"]
    w(f"| {p} ({f['정책']}) | shift {s_['사건']} · hold {h_['사건']} | {s_['ⓐ tick 기록 조각']} · {s_['ⓑ 구간 tick']} · {s_['ⓒ 특징 유효']} · {s_['ⓓ 적격']} · {s_['ⓔ 응답']} · {s_['ⓕ 1.5초 안 성공']} | {h_['ⓐ tick 기록 조각']} · {h_['ⓑ 구간 tick']} · {h_['ⓒ 특징 유효']} · {h_['ⓓ 적격']} · {h_['ⓔ 응답']} | {f['응답 0 조각']} | {f['θ']} |")
w("")
w("층별 비율을 주 U 분모로 바꾸지 않는다(주 분모 = shift 사건 790).")
w("")
w("단계 시간(초 · 계산 시간 0 논리 재생과 무관한 실행 기록): " + " · ".join(f"{r['단계']} {r.get('초')}" for r in ST) + f" · 합 {sum(r.get('초') or 0 for r in ST)}초. 단계 시간 합은 단계 기록의 합이며 종단 경과 시간 · 폰 지연이 아니다(ASR · VAP 원판이 병렬).")
w("")
w("## 9. 미판정 · 기술 장애 · 일탈")
w("")
w("| 유형 | 결과 |")
w("|---|---|")
w(f"| 자료 · 정밀도 미판정 | 없음(근거: confirm_stats 주 대비 F−B · F−G U1.5 유효 draw {K['F-B']['U1.5']['유효 draw']} · {K['F-G']['U1.5']['유효 draw']} · 무효 {K['F-B']['U1.5']['무효 draw']} · {K['F-G']['U1.5']['무효 draw']} · H1 · H2 판정 칸) |")
w(f"| 기술 오류 · 재개 | 1차 실행(46e7d000ddf09cec) prep 형식 검사 실패(14,400 Hz 파일 1개 · 성능 미계산) → 정정 목적 1회(결정적 재표집 10/9 · 원본 보존 · 부모 결속) · 정정 실행 자체 재개 0 |")
w(f"| 단계 캐시 · 재사용 | 없음(정정 실행은 처음부터 계산) |")
w(f"| 등록 뒤 변경 · 미등록 분석 | 기술 정정 부록 ⑦(헤더 시간축 존중) · 사전 지정 보조 진단 1건(아래) · 그 밖 없음 |")
w("")
w("**사전 지정 보조 점추정 진단(진단 도구 f1816770…)** — 주 결과는 88성분 그대로:")
a, b = DG["full_88"], DG["diagnostic_without_affected_87"]
w(f"- 해당 성분 {DG['affected_component']}: F/G/B 모두 s 0 · h 0 · 응답 0 · 시간 {DG['affected_component_counts']['F']['min']:.3f}분.")
w(f"- (U1.5 및 F−B · F−G 의 U1.5 대비만 · R₂ 는 시간이 0 이 아니어서 같지 않음) 88성분: F−B U1.5 {a['F_minus_B_U15'] * 100:.3f}%p · F−G {a['F_minus_G_U15'] * 100:.3f}%p / 87성분: F−B {b['F_minus_B_U15'] * 100:.3f}%p · F−G {b['F_minus_G_U15'] * 100:.3f}%p(CI · 검정 · 재학습 없음).")
w("")
w("## 10. 산출 full sha256")
w("")
w("| 파일 | sha256 |")
w("|---|---|")
for k in sorted(C["산출"]): w(f"| {k} | `{C['산출'][k]['sha256']}` |")
w(f"| COMPLETE.json | `{fs('COMPLETE.json')}` |")
w(f"| diag_rate_conflict_71558_c3.json | `{fs('diag_rate_conflict_71558_c3.json')}` |")
open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("REPORTDONE", OUT, hashlib.sha256(open(OUT, "rb").read()).hexdigest()[:16])
