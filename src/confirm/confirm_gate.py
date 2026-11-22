# -*- coding: utf-8 -*-
"""confirm_gate — 사전 등록된 확인 실행의 진입 gate.
역할: 71558 주 확인 1회 · 71631 전이 확인 1회를 여는 유일한 입구. 메타 검사가 모두 끝나기 전에는 내용 로더(음성 · 정답)를 부르지 않는다.
세 파일(순환 해시 없음): protocol.md → freeze-manifest.json(protocol sha256 · 동결 시각) → approval-receipt.json(protocol · manifest 결속) + sealed-registry.json.
gate 가 믿는 기대 해시는 **실행 인자로만** 받는다: manifest · receipt · sealed 등록 · 실행 image digest · 상태 파일 해시.
기본 검사: 평가 root 밖 고정 상태 저장소 · 외부 기대 상태 해시(두 번째 증인) · 기록 읽기 전 배타 잠금 · done 산출 결속 · 사건 순서 · 달력 시각 · hardlink · gate 자기 해시 · image/패키지 대조 · 등록 실행 의존성 23역할.
실행 상태 규칙:
  ① **초기화와 실행 분리**: `arm()` 이 메타 검사를 모두 통과한 묶음에 대해 목적별 armed 상태를 한 번만 만든다(manifest · receipt · sealed · root · 상태 폴더 identity 결속).
     `run_gate()` 는 상태가 없으면 **항상 거부**(첫 실행 "absent" 없음 · 상태 삭제는 처음이 아니라 누락 오류) · 스스로 상태를 만들지 않는다. 사건 순서 armed → start → [error|resume]* → done.
  ③ 잠금 = 고정 파일(지우지 않음) · loader 완료/오류 · 상태 기록 끝까지 유지 · 프로세스 종료 때 OS 가 해제(별도 프로세스 시험) · 핸들 비상속.
  ④ **권위 = 실행 기록**: 기록 append(fsync) → 상태 임시 파일 → fsync → 원자 교체 → 폴더 fsync. 그 사이 중단으로 기록이 한 줄 앞서면 자동 진행하지 않고 거부 → `repair()`(기술 사유)만 상태를 기록에 맞춘다. 끝 줄 손상도 거부.
  ⑤ 상태 경로 = 절대 경로 상수(HOME 재해석 없음) · 상태 폴더 (dev, inode) · realpath 를 armed 때 결속하고 매번 대조 · 파일은 링크를 따라가지 않고 열어 열린 핸들로 검사.
  ⑥ 패키지 목록 = 이름 PEP 503 정규화 · 소문자 · "이름==버전" 정렬 집합의 canon sha256 · image 는 digest.
  ⑦ 역할 공유: 모델 역할(MODEL_ROLES)끼리는 같은 실체(sha · inode · 경로) 금지 · 그 밖 역할은 manifest `shared_roles` 에 명시한 쌍만 같은 파일을 가리킬 수 있다(명시 없는 같은 경로 · inode 거부).
repair · 산출 규칙(빈 산출 done 수용 · 미반영 done → error 로 바꿔 loader 재실행 같은 경계 사례를 막는다):
  ⑧ **끝 줄 외부 증거**: 기록 한 줄을 append · fsync 한 직후 `CONFIRMGATELINE <seq> <event> <sha256(줄)>` 을 표준 오류로 내보낸다(실행 로그 = 외부 실행 증거).
     repair 는 사람이 그 로그에서 옮긴 `expect_tail` 이 실제 끝 줄 digest 와 같을 때만 진행한다. 증거가 없으면(로그에 줄이 없음) 자동 복구 없이 멈추고 명시적 기술 복구로 넘긴다.
  ⑨ **산출 공통 검사**: manifest `outputs` = {dir(절대 · 정규 · root/상태 저장소 밖), files(이름 목록), complete(완료 영수증 이름 ∈ files)}.
     run(loader 반환) · 기존 산출 반환 · repair(done) · 상태 load 가 같은 `check_outputs` 를 쓴다 — 비어 있지 않음 · 행 스키마 · 정규 절대 경로 · 중복 없음 ·
     **기대 산출 집합과 정확히 같음** · (파일 검사 때) 링크 아님 · 일반 파일 · nlink 1 · full sha256 · 크기.
  ⑩ **완료 증거 우선**: 새 실행 전에 기대 산출이 하나라도 있으면 거부 · 재개 전 또는 미완료 끝 줄(start/resume/error) repair 전에 완료 영수증이 있으면 거부
     (이미 끝난 실행을 error 로 후퇴시켜 loader 를 다시 부를 수 없다 · 명시적 기술 복구 대상).
  ⑪ **arm 중단 메타 복구**: arm 이 기록(armed 1줄) append 뒤 상태 쓰기 전에 죽으면 run · arm 은 계속 거부한다. 복구는 repair 에 외부 기대 해시(manifest · receipt · sealed · image)와
     끝 줄 증거를 함께 넘겨 메타 검사 전체 · armed 줄 identity(run_id 재계산 포함) · 기대 산출 부재를 대조한 경우에만 상태를 만든다. 기존 기록을 지워 처음으로 돌리지 않는다.
  ⑫ 잠금 · 기록 · 상태 임시 파일도 링크를 따라가지 않고 열어(O_NOFOLLOW · 임시 파일 O_EXCL) 열린 핸들로 일반 파일 · nlink 1 을 확인한다(O_NOFOLLOW 없는 Windows 는 경로 검사만).
     상태를 쓸 때마다 `CONFIRMGATESTATE <sha256>` 을 표준 오류로 내보내고, loader 예외에는 새 상태 해시를 `confirm_gate_state` 속성으로 붙인다.
합본 모델:
  ⑬ **합본 모델 선택자**: L2-head · L2m-head artifact 는 선택자 descriptor(r1-model-selector-1)다. 위치 = <base>/frozen/selectors/<역할>.json · 컨테이너 경로 = <base> 기준.
     역할 → 키 고정(L2-head → L2 · L2m-head → L2m) · 서로 sibling · 같은 컨테이너(위치 · sha 대조) · 컨테이너를 풀어 고른 객체의 pickle sha · 형 · 구성 대조 ·
     **두 객체 sha 가 달라야 함** · 컨테이너 공유 예외는 이 한 쌍에만(다른 모델 역할 artifact 가 그 컨테이너와 같은 sha 면 거부). 바깥 descriptor sha 차이만으로 통과하지 않는다.
정정 경로(71558 1차 실행의 prep 기술 실패 뒤):
  ⑭ **정정 목적 하나만 추가**: `71558-primary-correction-once`(자료 71558 · 분석 · 가설 · 모델 · 운영점은 71558-primary-once 와 같음). 기존 두 목적의 동작은 바꾸지 않는다.
     이 목적일 때만 _meta 끝에서 check_correction: ① 정정 descriptor(art/confirm/frozen/correction_71558.json · r1-correction-1)가 preprocess 역할 설명 파일에 full sha 로 결속
     (→ manifest → receipt) ② descriptor 의 부모 칸이 실제 부모 상태 저장소(STATE_DIR/71558-primary-once)와 맞음 — 부모 잠금을 잡고 **읽기만** 해서 state · ledger 파일 sha ·
     사슬 · 사건 순서 · 끝 digest · 마지막 = error · done 없음 · 첫 줄 identity(run_id · manifest · receipt · sealed · root) · error 사유 대조 ③ 사용자 확정 문구에 부모 run_id 포함.
     자식 상태는 STATE_DIR/71558-primary-correction-once 에 따로 만든다(목적별 1회 arm · 이후 규칙 동일). 부모 상태 · 기록을 옮기거나 지우거나 고치지 않는다.
사용(CLI): python -I confirm_gate.py dry|arm|repair --root <동결 폴더> --purpose 71558-primary-once --expect-manifest <hex> --expect-receipt <hex> --expect-sealed <hex> --expect-image sha256:<hex> [--expect-state <hex>] [--resume-reason crash] [--reason crash] [--expect-tail <hex>]
           repair: 상태가 있으면 --expect-state · --expect-tail · --reason · 상태가 없으면(arm 중단) 추가로 --expect-manifest/receipt/sealed/image 와 R1_CONFIRM_INTENT.
           (추가 의도 표시: 환경 R1_CONFIRM_INTENT=<purpose>) · 내용 로더는 확인 실행기만 run_gate(..., loader=...) 로 넘긴다.
합성 시험: test_confirm_gate.py(경계 표 · 반례 · 회귀)."""
import os, re, sys, json, math, hashlib, time, stat, pickle, posixpath
from datetime import datetime, timezone
import numpy as np

SCHEMA, RSCHEMA, SSCHEMA = "r1-confirm-4", "r1-receipt-1", "r1-sealed-1"
PURPOSE = {"71558-primary-once": "71558", "71631-transfer-once": "71631", "71558-primary-correction-once": "71558"}
CORR = {"71558-primary-correction-once": {"parent": "71558-primary-once", "descriptor": "art/confirm/frozen/correction_71558.json"}}   # ⑭ 정정 목적 → 부모 목적 · descriptor 위치
CORR_TOP = ["schema", "child_purpose", "parent", "failure", "conflict", "rule", "limits", "diagnostics"]
CORR_PARENT = ["purpose", "root", "run_id", "state_sha256", "ledger_sha256", "ledger_tip", "manifest_sha256", "receipt_sha256", "sealed_sha256", "last_event", "error_reason"]
REG = ("B", "F", "G")                                  # 등록 정책(H1 · H2) · 그 밖 이름은 미등록 비교군
GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]; GS = [f"{l:.1f}" for l in GRID]
CONST = {"alpha_formula": "127/2448", "beta_formula": "41/5.365361111111111", "delta_probability": 0.016241, "rho": 0.8,
         "lambda_grid": GRID, "split_repeats": 25, "split_seed": 20261110, "exceed_target": 0.1, "wait_margin": 0.7, "wait_seconds": 0.35}
EVALS, MAXEXC = 50, 5                                  # 50평가 중 초과 5 까지 적격 · 6 부터 부적격(등록 규칙)
REQ_ROLES = ("fit-cal-assignment", "inventory", "evaluator", "final-train", "confirm-runner", "confirm-gate", "ci-tool", "preprocess", "label-extractor",
             "vap-model", "asr-model", "F-spec", "F-model", "G-model", "L2-head", "L2m-head", "smart-turn-model", "aux-policy-code", "stability-models",
             "surrogate-code", "transfer-eval", "service-ref", "llm-revision")   # 등록된 실행 의존성 전체
TECH_REASONS = ("crash", "oom", "infra-restart")       # 결과와 독립인 기술 장애만 재개 사유
HEX = re.compile(r"[0-9a-f]{64}"); IMG = re.compile(r"sha256:[0-9a-f]{64}")
STATE_DIR = "/srv/phd_exp/confirm_state"   # 고정 상태 저장소(평가 root 밖 · 절대 경로 상수 · HOME 재해석 없음) · 시험만 모듈 속성으로 바꾼다
MODEL_ROLES = ("F-model", "G-model", "L2-head", "L2m-head", "vap-model", "asr-model", "smart-turn-model", "stability-models")   # 서로 같은 실체 금지
EVENTS = ("armed", "start", "resume", "error", "done")
SEL_PAIR = {"L2-head": "L2", "L2m-head": "L2m"}                    # ⑬: 같은 컨테이너 공유가 허용되는 유일한 모델 역할 쌍 · 역할 → 키

class GateReject(Exception): pass
def no(msg): raise GateReject(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def rb(p):
    with open(p, "rb") as f: return f.read()
def canon(x): return sha(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8"))
def self_sha(): return sha(rb(os.path.abspath(__file__)))

# ── 엄격 JSON ──
def _pairs(ps):
    d = {}
    for k, v in ps:
        if k in d: no(f"중복 JSON 키 {k}")
        d[k] = v
    return d
def _const(x): no(f"JSON 비유한 상수 {x}")
def sjson(b):
    try: return json.loads(b.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_const)
    except GateReject: raise
    except Exception as e: no(f"JSON 해석 실패 {type(e).__name__}")
def keys(d, want, where):
    if not isinstance(d, dict): no(f"{where} 객체 아님")
    if set(d) != set(want): no(f"{where} 필드 다름 · 빠짐 {sorted(set(want) - set(d))} · 여분 {sorted(set(d) - set(want))}")
def hx(x, where):
    if not (isinstance(x, str) and HEX.fullmatch(x)): no(f"{where} 64자 소문자 hex 아님")
def num(x, where):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x): no(f"{where} 유한 수 아님")
def integer(x, where):
    if isinstance(x, bool) or not isinstance(x, int): no(f"{where} 정수 아님")
def text(x, where):
    if not (isinstance(x, str) and x.strip()): no(f"{where} 빈 문자열")
def tstamp(x, where):
    """ISO 8601 · 타임존 필수 · 달력상 실재하는 시각."""
    if not isinstance(x, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?([+-]\d\d:\d\d|Z)", x): no(f"{where} 시각 형식")
    try: t = datetime.fromisoformat(x.replace("Z", "+00:00"))
    except ValueError: no(f"{where} 시각이 달력상 없음")
    if t.tzinfo is None or t.utcoffset() is None or abs(t.utcoffset().total_seconds()) > 14 * 3600: no(f"{where} 타임존")
    return t
def now_dt(now):
    return tstamp(now, "현재 시각") if now is not None else datetime.now(timezone.utc).replace(microsecond=0)

# ── 경로 · 스냅샷(TOCTOU: 검사한 bytes 를 그대로 넘기고 로더 직전 identity 재확인) ──
def safe_path(root, rel):
    if not isinstance(rel, str) or not rel or os.path.isabs(rel) or "\\" in rel or rel.startswith("/"): no(f"경로 형식 {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts): no(f"상대 상위 · 비정규 경로 {rel!r}")
    rr = os.path.realpath(root); cur = rr
    for p in parts:
        cur = os.path.join(cur, p)
        if os.path.islink(cur): no(f"링크 경로 {rel!r}")
    full = os.path.realpath(os.path.join(rr, *parts))
    if os.path.commonpath([rr, full]) != rr: no(f"root 밖 경로 {rel!r}")
    if not os.path.isfile(full): no(f"파일 없음 {rel!r}")
    if os.stat(full).st_nlink > 1: no(f"hardlink 별칭 {rel!r}")
    return full
def snap(root, rel):
    p = safe_path(root, rel); b = rb(p); st = os.stat(p)
    return {"path": rel, "full": p, "bytes": b, "sha256": sha(b), "id": (st.st_size, st.st_mtime_ns, st.st_ino), "dev": (st.st_dev, st.st_ino)}
def identity_ok(s):
    p = safe_path(s["root"], s["path"]); st = os.stat(p)
    return (st.st_size, st.st_mtime_ns, st.st_ino) == s["id"] and sha(rb(p)) == s["sha256"]

# ── 등록 규칙(경계 포함) ──
def lam_star_counts(cnt):
    ok = [l for l, s in zip(GRID, GS) if cnt[s] <= MAXEXC]; return max(ok) if ok else None
def halves(comps, seed=20261110, R=25):
    rng = np.random.default_rng(seed); cs = sorted(comps); out = []
    for _ in range(R):
        pm = rng.permutation(len(cs)); out.append(sorted(cs[i] for i in pm[: len(cs) // 2]))
    return out
def ci_status(orig_den, invalid_frac):
    return "미판정" if orig_den == 0 or invalid_frac > 0.01 else "판정"
def h1(lower, F_gate_ok, ci="판정"):
    if ci != "판정": return "미판정"
    return "성립" if (F_gate_ok and lower > 0) else "불성립"              # 엄격: L = 0 은 불성립
def h2(lower, delta, F_gate_ok, G_gate_ok, h1_res, ci="판정"):
    if h1_res != "성립": return "검정 안 함(고정 순서)"
    if ci != "판정": return "미판정"
    return "성립" if (F_gate_ok and G_gate_ok and lower > -delta) else "불성립"   # 엄격: L = −δ 은 불성립

# ── 실행 환경 ──
def measure_packages():
    """실행 중인 파이썬의 설치 패키지 — 이름 PEP 503 정규화(연속 -_. → -) · 소문자 · "이름==버전" 의 정렬 집합 canon sha256(정규화 고정)."""
    from importlib import metadata
    return canon(sorted({f"{re.sub(r'[-_.]+', '-', (d.metadata['Name'] or '')).lower()}=={d.version}" for d in metadata.distributions()}))

# ── manifest · receipt · sealed 검사 ──
def check_sealed(S, purpose):
    keys(S, ["schema_version", "datasets", "upstream_excluded_sha256"], "sealed")
    if S["schema_version"] != SSCHEMA: no("sealed schema")
    hx(S["upstream_excluded_sha256"], "sealed.upstream_excluded_sha256")
    ds = S["datasets"]; keys(ds, list(PURPOSE.values()), "sealed.datasets")
    for k, v in ds.items():
        keys(v, ["split_sha256", "source_inventory_sha256", "expected_components", "expected_files"], f"sealed.{k}")
        hx(v["split_sha256"], f"sealed.{k}.split"); hx(v["source_inventory_sha256"], f"sealed.{k}.inventory")
        integer(v["expected_components"], f"sealed.{k}.comp"); integer(v["expected_files"], f"sealed.{k}.files")
    return ds[PURPOSE[purpose]]
def check_manifest(M, purpose, sealed_ds):
    keys(M, ["schema_version", "purpose", "protocol_sha256", "frozen_at", "policy", "constants", "cal", "artifacts", "shared_roles", "dataset", "runtime", "outputs"], "manifest")
    if M["schema_version"] != SCHEMA: no(f"알 수 없는 schema {M['schema_version']!r}")
    if M["purpose"] != purpose: no("manifest 목적이 실행 목적과 다름")
    hx(M["protocol_sha256"], "protocol_sha256"); tstamp(M["frozen_at"], "동결 시각")
    C = M["constants"]; keys(C, list(CONST), "constants")
    for k, v in CONST.items():
        if k == "lambda_grid":
            if not isinstance(C[k], list) or len(C[k]) != len(v): no("λ 격자 다름")
            for a, b in zip(C[k], v): num(a, "λ 격자"); (a == b) or no("λ 격자 다름")
        elif isinstance(v, str):
            if C[k] != v: no(f"상수 {k} 다름")
        else:
            (integer if isinstance(v, int) else num)(C[k], f"상수 {k}")
            if C[k] != v: no(f"상수 {k} 다름 {C[k]} ≠ {v}" + (" (δ %p/확률 단위 혼동?)" if k == "delta_probability" else ""))
    P = M["policy"]; keys(P, ["F_spec_sha256", "F_model_sha256", "G_model_sha256", "selected_lambda", "theta", "eligible"], "policy")
    for k in ("F_spec_sha256", "F_model_sha256", "G_model_sha256"):
        if P[k] is None: no(f"{k} 없음(F 미선정?)")
        hx(P[k], k)
    for k in ("selected_lambda", "theta", "eligible"): keys(P[k], REG, f"policy.{k}")
    A = M["artifacts"]
    if not isinstance(A, list): no("artifacts 목록 아님")
    roles = {}
    for a in A:
        keys(a, ["role", "path", "sha256"], "artifact"); text(a["role"], "artifact.role"); hx(a["sha256"], f"artifact {a['role']}")
        if a["role"] in roles: no(f"artifact 역할 중복 {a['role']}")
        roles[a["role"]] = a
    if set(roles) != set(REQ_ROLES): no(f"artifact 역할 다름 · 빠짐 {sorted(set(REQ_ROLES) - set(roles))} · 여분 {sorted(set(roles) - set(REQ_ROLES))}")
    group = shared_groups(M["shared_roles"])
    for r1 in roles:
        for r2 in roles:
            if r1 >= r2: continue
            same_g = group.get(r1, r1) == group.get(r2, r2)
            if roles[r1]["path"] == roles[r2]["path"] and not same_g: no(f"artifact {r1} 와 {r2} 가 같은 경로(shared_roles 에 명시되지 않음 · 예: F/G 같은 파일)")
            if same_g and (roles[r1]["path"] != roles[r2]["path"] or roles[r1]["sha256"] != roles[r2]["sha256"]): no(f"shared_roles {r1} · {r2} 가 같은 파일이 아님")
            if r1 in MODEL_ROLES and r2 in MODEL_ROLES and roles[r1]["sha256"] == roles[r2]["sha256"]: no(f"모델 역할 {r1} 와 {r2} 가 같은 실체(sha)")
    if roles["confirm-gate"]["sha256"] != self_sha(): no("confirm-gate artifact 해시가 지금 실행 중인 gate 와 다름")
    if roles["F-spec"]["sha256"] != P["F_spec_sha256"]: no("F spec 해시 불일치")
    if roles["F-model"]["sha256"] != P["F_model_sha256"]: no("F 모델 해시 불일치")
    if roles["G-model"]["sha256"] != P["G_model_sha256"]: no("G 모델 해시 불일치")
    D = M["dataset"]; keys(D, ["id", "partition", "split_sha256", "source_inventory_sha256", "expected_components", "expected_files"], "dataset")
    if D["id"] != PURPOSE[purpose]: no(f"자료 {D['id']!r} 가 목적 {purpose} 과 다름")
    if D["partition"] != "confirm": no(f"분할 {D['partition']!r} — 확인분만 허용(예비분 · 전체 분할 금지)")
    hx(D["split_sha256"], "dataset.split"); hx(D["source_inventory_sha256"], "dataset.inventory")
    integer(D["expected_components"], "dataset.comp"); integer(D["expected_files"], "dataset.files")
    for k in ("split_sha256", "source_inventory_sha256", "expected_components", "expected_files"):
        if D[k] != sealed_ds[k]: no(f"자료 {k} 가 sealed 등록과 다름")
    if roles["inventory"]["sha256"] != D["source_inventory_sha256"]: no("inventory artifact 해시가 dataset 과 다름")
    R = M["runtime"]; keys(R, ["image_digest", "packages_sha256"], "runtime")
    if not (isinstance(R["image_digest"], str) and IMG.fullmatch(R["image_digest"])): no("image digest 형식")
    hx(R["packages_sha256"], "runtime.packages")
    K = M["cal"]; keys(K, ["components", "evaluations", "halves_sha256", "exceed_counts"], "cal")
    if not isinstance(K["components"], list) or not K["components"]: no("cal 실체 없음")
    for c in K["components"]: text(c, "cal 성분")
    if len(set(K["components"])) != len(K["components"]): no("cal 성분 중복")
    integer(K["evaluations"], "cal.evaluations")
    if K["evaluations"] != EVALS: no("cal 평가 수 다름")
    keys(K["halves_sha256"], REG, "cal.halves_sha256"); keys(K["exceed_counts"], REG, "cal.exceed_counts")
    hv = canon(halves(K["components"], CONST["split_seed"], CONST["split_repeats"]))
    st = {}
    for p in REG:
        hx(K["halves_sha256"][p], f"halves {p}")
        if K["halves_sha256"][p] != hv: no(f"정책 {p} 의 반분 목록이 공통 반분(seed · R 재생성)과 다름")
        cn = K["exceed_counts"][p]; keys(cn, GS, f"exceed_counts.{p}")
        for s in GS:
            integer(cn[s], f"초과 수 {p} {s}")
            if not 0 <= cn[s] <= EVALS: no(f"초과 수 범위 {p} {s}")
        ls = lam_star_counts(cn); lam, th, el = P["selected_lambda"][p], P["theta"][p], P["eligible"][p]
        if not isinstance(el, bool): no(f"eligible {p} bool 아님")
        if th is not None:
            num(th, f"θ {p}")
            if not 0.0 <= th <= 1.0: no(f"θ {p} 범위")
        if ls is None:
            if el or lam is not None: no(f"정책 {p}: 적격 λ 없음인데 λ {lam} · 적격 {el} 로 표시(0.4 대체 측정을 주가설 적격으로 바꿀 수 없음)")
            st[p] = "적격 λ 없음(λ 0.4 θ 로 기술 측정 · H1/H2 위험 gate 실패)"
        else:
            if lam is None: no(f"λ {p} 누락")
            num(lam, f"λ {p}")
            if not el or lam != ls: no(f"정책 {p}: 기록 초과 수의 λ* {ls} 와 manifest λ {lam} · 적격 {el} 불일치")
            st[p] = "정상 무응답(θ 없음 · 유용성 0 기록)" if th is None else "적격"
    return roles, st
def check_roles(b, K, S):
    R = sjson(b); keys(R, ["fit", "cal", "excluded_upstream"], "roles")
    for k in R:
        if not isinstance(R[k], list) or len(set(R[k])) != len(R[k]): no(f"roles.{k} 목록 · 중복")
    fit, cal, ex = set(R["fit"]), set(R["cal"]), set(R["excluded_upstream"])
    if not fit or not cal: no("fit 또는 cal 비어 있음")
    if fit & cal: no("fit/cal 성분 중첩")
    if ex & (fit | cal): no("상류 제외 성분이 fit/cal 에 들어감")
    if canon(sorted(ex)) != S["upstream_excluded_sha256"]: no("상류 제외 목록이 sealed 등록과 다름(누락 · 추가)")
    if not set(K["components"]) <= cal: no("탐침 cal 성분이 최종 cal 목록 밖")
def check_inventory(b, D):
    inv = sjson(b)
    if not isinstance(inv, list): no("inventory 목록 아님")
    files, comps = [], set()
    for r in inv:
        keys(r, ["component", "file"], "inventory 행"); text(r["component"], "inv.comp"); text(r["file"], "inv.file")
        files.append(r["file"]); comps.add(r["component"])
    if len(set(files)) != len(files): no("inventory 파일 중복")
    if len(comps) != D["expected_components"] or len(files) != D["expected_files"]: no(f"inventory 성분 {len(comps)} · 파일 {len(files)} — 기대와 다름(누락 · 추가)")
def check_receipt(Rc, purpose, proto_sha, man_sha, frozen_at, now):
    keys(Rc, ["schema_version", "purpose", "protocol_sha256", "manifest_sha256", "user_confirmation", "confirmed_at", "scope"], "receipt")
    if Rc["schema_version"] != RSCHEMA: no("receipt schema")
    if Rc["purpose"] != purpose: no("receipt 목적 다름")
    text(Rc["user_confirmation"], "사용자 확정 문구")
    if PURPOSE[purpose] not in Rc["user_confirmation"]: no("사용자 확정 문구에 자료 이름이 없음")
    t = tstamp(Rc["confirmed_at"], "확정 시각")
    if t < tstamp(frozen_at, "동결 시각"): no("확정 시각이 동결 시각보다 앞섬")
    if t > now: no("확정 시각이 지금보다 미래")
    keys(Rc["scope"], ["dataset", "max_runs"], "receipt.scope")
    if Rc["scope"]["dataset"] != PURPOSE[purpose]: no("receipt scope 의 자료가 목적과 다름(71558 · 71631 허가 분리)")
    integer(Rc["scope"]["max_runs"], "max_runs")
    if Rc["scope"]["max_runs"] != 1: no("max_runs 는 1")
    hx(Rc["protocol_sha256"], "receipt.protocol"); hx(Rc["manifest_sha256"], "receipt.manifest")
    if Rc["protocol_sha256"] != proto_sha: no("receipt 의 protocol 해시가 실제와 다름")
    if Rc["manifest_sha256"] != man_sha: no("receipt 의 manifest 해시가 실제와 다름")
def shared_groups(SH):
    """shared_roles = [[역할, 역할], …] → 역할 → 대표. 모델 역할은 공유할 수 없다."""
    if not isinstance(SH, list): no("shared_roles 목록 아님")
    g, seen = {}, set()
    for pr in SH:
        if not (isinstance(pr, list) and len(pr) == 2 and all(isinstance(x, str) for x in pr)) or pr[0] == pr[1]: no(f"shared_roles 항목 형식 {pr!r}")
        if any(x not in REQ_ROLES for x in pr): no(f"shared_roles 에 등록 밖 역할 {pr!r}")
        if any(x in MODEL_ROLES for x in pr): no(f"모델 역할은 공유할 수 없음 {pr!r}")
        k = tuple(sorted(pr))
        if k in seen: no(f"shared_roles 중복 {pr!r}")
        seen.add(k); a, b = g.get(pr[0], pr[0]), g.get(pr[1], pr[1]); rep = min(a, b)
        for r in list(g) + list(pr):
            if g.get(r, r) in (a, b): g[r] = rep
    return g
def check_artifact_aliases(snaps, SH):
    group = shared_groups(SH); ids, fulls = {}, {}
    for r, s_ in snaps.items():
        gr = group.get(r, r)
        if s_["dev"] in ids and ids[s_["dev"]][1] != gr: no(f"artifact {r} 와 {ids[s_['dev']][0]} 가 같은 실체(inode · shared_roles 에 없음)")
        ids.setdefault(s_["dev"], (r, gr))
        if s_["full"] in fulls and fulls[s_["full"]][1] != gr: no(f"artifact {r} 와 {fulls[s_['full']][0]} 정규 경로 중복(shared_roles 에 없음)")
        fulls.setdefault(s_["full"], (r, gr))

# ── 고정 상태 저장소(평가 root 밖) ──
def state_paths(purpose, root):
    sd = STATE_DIR
    if not os.path.isabs(sd): no("상태 저장소 경로가 절대 경로가 아님")
    d = os.path.join(sd, purpose); rr = os.path.realpath(root)
    for p in (sd, d):
        if os.path.lexists(p) and (os.path.islink(p) or not os.path.isdir(p)): no(f"상태 저장소 경로가 링크 · 파일 {p}")
    rs = os.path.realpath(sd) if os.path.exists(sd) else os.path.abspath(sd)
    try: cp = os.path.commonpath([rs, rr])
    except ValueError: cp = None                         # 다른 드라이브 = 겹치지 않음
    if cp in (rs, rr): no("상태 저장소와 평가 root 가 겹침")
    return {"dir": d, "lock": os.path.join(d, "lock"), "ledger": os.path.join(d, "ledger.jsonl"), "state": os.path.join(d, "state.json")}
def read_plain(p, where):
    """링크를 따라가지 않고 열어 · 열린 핸들로 일반 파일 · nlink 1 을 확인한 뒤 읽는다(검사 뒤 교체 경쟁 방지)."""
    if os.path.islink(p): no(f"{where} 이 링크")
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode): no(f"{where} 이 일반 파일 아님")
        if st.st_nlink > 1: no(f"{where} hardlink 별칭")
        with os.fdopen(os.dup(fd), "rb") as f: return f.read()
    finally: os.close(fd)
def _open_plain(p, flags, where, mode=0o600):
    """쓰기용 열기: 링크를 따라가지 않고(O_NOFOLLOW) 열어 열린 핸들로 일반 파일 · nlink 1 확인. 반환 fd."""
    if os.path.islink(p): no(f"{where} 이 링크")
    fd = os.open(p, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), mode)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1: os.close(fd); no(f"{where} 이 일반 파일 아님 · hardlink")
    return fd
def emit(tag, *xs): print(tag, *xs, file=sys.stderr, flush=True)
def dir_id(d):
    st = os.stat(d); return [int(st.st_dev), int(st.st_ino)]
class StateLock:
    """목적별 배타 잠금(고정 파일 · 지우지 않음) · 기록을 읽기 전에 잡고 loader 완료/오류 · 상태 기록 끝까지 쥔다 · 프로세스가 죽으면 OS 가 푼다.
    핸들은 상속되지 않는다(PEP 446) — loader 는 떼어 낸 자식 프로세스를 남기지 않는다(실행기 계약)."""
    def __init__(self, sp, create=False): self.sp = sp; self.f = None; self.create = create
    def __enter__(self):
        if not os.path.isdir(self.sp["dir"]):
            if not self.create: no("상태 저장소 없음 — 초기화(arm) 안 됨 또는 삭제")
            os.makedirs(self.sp["dir"], exist_ok=True)
        if os.path.lexists(self.sp["lock"]) and (os.path.islink(self.sp["lock"]) or not os.path.isfile(self.sp["lock"]) or os.stat(self.sp["lock"]).st_nlink > 1): no("잠금 파일이 일반 파일 아님")
        f = os.fdopen(_open_plain(self.sp["lock"], os.O_RDWR | os.O_CREAT, "잠금 파일"), "r+b")
        try:
            if os.name == "nt":
                import msvcrt; f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl; fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close(); no("같은 목적의 실행이 진행 중(배타 잠금 실패 · 재개 사유로도 열 수 없음)")
        self.f = f; return self
    def __exit__(self, *a):
        try:
            if os.name == "nt":
                import msvcrt; self.f.seek(0); msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        finally: self.f.close()
IDK = ("run_id", "purpose", "manifest_sha256", "receipt_sha256", "sealed_sha256", "root")
def ledger_raw(sp):
    if not os.path.lexists(sp["ledger"]): return []
    raw = read_plain(sp["ledger"], "실행 기록")
    if raw and not raw.endswith(b"\n"): no("실행 기록 끝 손상(쓰다 멈춘 줄) — 명시적 기술 복구 필요")
    return raw.splitlines()
def chain(L):
    E, prev = [], "0" * 64
    for i, ln in enumerate(L):
        e = sjson(ln)
        if not isinstance(e, dict) or e.get("seq") != i or e.get("prev") != prev: no(f"실행 기록 사슬 깨짐(줄 {i})")
        E.append(e); prev = sha(ln)
    return E, prev
NEXT = {"armed": (None,), "start": ("armed",), "resume": ("start", "resume", "error"), "error": ("start", "resume"), "done": ("start", "resume")}
def check_events(E, purpose):
    """사건 순서(armed → start → [error|resume]* → done) · 단일 identity · 사유 · 필수 필드 · 시각."""
    want = ["seq", "prev", *IDK, "event", "reason", "ts", "outputs"]
    for i, e in enumerate(E):
        keys(e, want, f"실행 기록 {i}"); tstamp(e["ts"], f"실행 기록 {i} 시각")
        if e["event"] not in EVENTS: no(f"실행 기록 {i} 사건 {e['event']!r}")
        for k in IDK:
            if e[k] != E[0][k]: no(f"실행 기록 {i} 의 {k} 가 첫 기록과 다름(단일 실행 위반)")
        if e["purpose"] != purpose: no("실행 기록 목적 다름")
        prev = E[i - 1]["event"] if i else None; ev = e["event"]
        if prev not in NEXT[ev]: no(f"실행 기록 순서 위반 {prev} → {ev}")
        if ev in ("armed", "start", "done") and e["reason"] is not None: no(f"{ev} 에 사유가 있음")
        if ev == "resume" and e["reason"] not in TECH_REASONS: no("resume 사유가 기술 장애가 아님")
        if ev == "error": text(e["reason"], "error 사유")
        if (ev == "done") != (e["outputs"] is not None): no("산출 결속은 done 에만 · done 에는 반드시")
SKEYS = ["purpose", *IDK[:1], "root", "manifest_sha256", "receipt_sha256", "sealed_sha256", "state_dir", "dir_id", "status", "length", "tip", "outputs"]
def state_load(sp, purpose, root, expect_state, OD):
    """상태 파일(외부 기대 해시) · 실행 기록 · 상태 폴더 identity 를 서로 대조. 상태가 없으면 항상 거부(첫 실행 = arm 뒤). 반환 (E, S, L)."""
    hx(expect_state, "외부 기대 상태 해시")
    if not os.path.isdir(sp["dir"]) or not os.path.lexists(sp["state"]): no("상태 없음 — 초기화(arm) 안 됨 또는 삭제(처음 실행으로 보지 않음)")
    sb = read_plain(sp["state"], "상태 파일")
    if sha(sb) != expect_state: no("상태 파일 해시가 외부 기대 상태와 다름(변조 · rollback)")
    S = sjson(sb); keys(S, SKEYS, "상태")
    if S["purpose"] != purpose: no("상태 목적 다름")
    if S["state_dir"] != os.path.realpath(sp["dir"]) or S["dir_id"] != dir_id(sp["dir"]): no("상태 폴더 identity 가 초기화 때와 다름(경로 · 폴더 교체)")
    L = ledger_raw(sp); E, tip = chain(L)
    if len(E) == S["length"] + 1 and E and chain(L[:-1])[1] == S["tip"]: no("실행 기록이 상태보다 한 줄 앞섬(기록과 상태 쓰기 사이 중단) — 실행 로그의 CONFIRMGATELINE digest 로 repair(기술 사유) 한 뒤 다시 호출")
    if not E or len(E) != S["length"] or tip != S["tip"]: no("실행 기록 길이 · 끝 digest 가 상태와 다름(마지막 항목 변조 · 잘림 · 삭제)")
    check_events(E, purpose); last = E[-1]
    if S["status"] != last["event"] or S["outputs"] != last["outputs"]: no("상태와 마지막 기록이 다름")
    if last["event"] == "done": check_outputs(last["outputs"], OD, files=False)
    for k in IDK:
        if S[k] != last[k]: no(f"상태 identity 와 기록이 다름({k})")
    if S["root"] != os.path.realpath(root): no("이 목적은 다른 평가 root 에서 초기화됨(root 복사로 재시작 금지)")
    return E, S, L
def decide(S, man_sha, rc_sha, sealed_sha, resume_reason):
    if S["manifest_sha256"] != man_sha or S["receipt_sha256"] != rc_sha or S["sealed_sha256"] != sealed_sha: no("이 목적의 초기화 · 기존 실행과 다른 manifest/receipt/sealed — 새 protocol 실행은 이 목적으로 허용 안 함")
    if S["status"] == "done":
        if resume_reason is not None: no(f"완료된 실행의 재시도 금지(사유 {resume_reason!r} · 결과는 보존 · 새 판정 없음)")
        return ("기존 산출", S["run_id"])
    if S["status"] == "armed":
        if resume_reason is not None: no("재개할 실행이 없음(초기화만 됨)")
        return ("새 실행", S["run_id"])
    if resume_reason is None: no("진행 · 오류 기록이 있는 실행 — 재개 사유 필요")
    if resume_reason not in TECH_REASONS: no(f"재개 사유 {resume_reason!r} 는 기술 장애가 아님(성능 · 위험 · CI 결과로 재실행 금지)")
    return ("재개", S["run_id"])
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
def _overlap(a, b):
    try: cp = os.path.commonpath([a, b])
    except ValueError: return False                     # 다른 드라이브
    return cp in (a, b)
def check_outputs_decl(OD, root):
    """manifest outputs 선언: 절대 · 정규 dir(평가 root · 상태 저장소 밖) · 이름 목록 · 완료 영수증 이름. 반환 기대 경로 정렬 목록."""
    keys(OD, ["dir", "files", "complete"], "manifest.outputs")
    d = OD["dir"]
    if not (isinstance(d, str) and os.path.isabs(d) and os.path.normpath(d) == d): no("outputs.dir 가 정규 절대 경로가 아님")
    if os.path.lexists(d) and (os.path.islink(d) or not os.path.isdir(d) or os.path.realpath(d) != d): no("outputs.dir 가 링크 · 파일 · 비정규")
    if _overlap(d, os.path.realpath(root)): no("outputs.dir 가 평가 root 와 겹침")
    if _overlap(d, os.path.realpath(STATE_DIR) if os.path.exists(STATE_DIR) else os.path.abspath(STATE_DIR)): no("outputs.dir 가 상태 저장소와 겹침")
    F = OD["files"]
    if not isinstance(F, list) or not F: no("outputs.files 비어 있음")
    for f in F:
        if not (isinstance(f, str) and NAME.fullmatch(f)): no(f"outputs.files 이름 형식 {f!r}")
    if len(set(F)) != len(F): no("outputs.files 중복")
    if OD["complete"] not in F: no("outputs.complete 가 files 에 없음")
    return sorted(os.path.join(d, f) for f in F)
def check_outputs(O, OD, files=True):
    """산출 결속 공통 검사(run · 기존 산출 반환 · repair · 상태 load): 비어 있지 않음 · 행 스키마 · 정규 절대 경로 · 중복 없음 · 기대 집합과 같음 · (files) 파일 bytes 대조."""
    if not isinstance(O, list) or not O: no("산출 목록이 비어 있음 · 목록 아님")
    want = sorted(os.path.join(OD["dir"], f) for f in OD["files"]); seen = []
    for o in O:
        keys(o, ["path", "sha256", "size"], "산출 행"); hx(o["sha256"], "산출 sha256"); integer(o["size"], "산출 크기")
        p = o["path"]
        if not (isinstance(p, str) and os.path.isabs(p) and os.path.normpath(p) == p): no(f"산출 경로가 정규 절대 경로가 아님 {p!r}")
        if o["size"] < 0: no("산출 크기 음수")
        seen.append(p)
    if len(set(seen)) != len(seen): no("산출 경로 중복")
    if seen != sorted(seen) or seen != want: no("산출 집합이 manifest 기대 산출과 다름(누락 · 추가 · 순서)")
    if files:
        for o in O:
            p = o["path"]
            if not os.path.lexists(p): no(f"기존 산출 없음 {p} — 데이터를 다시 읽지 않음")
            if os.path.realpath(p) != p: no(f"산출 경로에 링크 {p}")
            b = read_plain(p, f"산출 {os.path.basename(p)}")
            if sha(b) != o["sha256"] or len(b) != o["size"]: no(f"기존 산출 불일치 {p}")
def verify_outputs(O, OD): check_outputs(O, OD, files=True)
def complete_exists(OD): return os.path.lexists(os.path.join(OD["dir"], OD["complete"]))
def any_output_exists(OD): return any(os.path.lexists(os.path.join(OD["dir"], f)) for f in OD["files"])
def output_manifest(out, OD):
    """loader 반환 → 산출 결속. 형식 · 집합이 어긋나면 RuntimeError(loader 가 돈 뒤이므로 error 기록 대상)."""
    if not isinstance(out, dict) or not isinstance(out.get("outputs"), list) or not out["outputs"]: raise RuntimeError("loader 산출 목록 없음")
    O = []
    try:
        for p in out["outputs"]:
            if not (isinstance(p, str) and os.path.isabs(p)): raise GateReject(f"산출 경로 {p!r}")
            p = os.path.normpath(p)
            if os.path.realpath(p) != p: raise GateReject(f"산출 경로에 링크 · 비정규 {p!r}")
            b = read_plain(p, f"산출 {os.path.basename(p)}"); O.append({"path": p, "sha256": sha(b), "size": len(b)})
        O = sorted(O, key=lambda o: o["path"]); check_outputs(O, OD, files=True)
    except (GateReject, OSError) as e: raise RuntimeError(f"loader 산출 검사 실패: {e}")
    return O
def _fsync_dir(d):
    if os.name == "nt": return
    fd = os.open(d, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def ledger_append(sp, L, ev):
    """권위 = 실행 기록. ① 기록 한 줄 append + fsync ② 상태 임시 파일 → fsync → 원자 교체 → 폴더 fsync. ①과 ② 사이 중단은 다음 호출이 "한 줄 앞섬" 으로 멈추고 repair 로만 맞춘다."""
    prev = sha(L[-1]) if L else "0" * 64
    ln = json.dumps({"seq": len(L), "prev": prev, **ev}, ensure_ascii=False, sort_keys=True).encode("utf-8")
    with os.fdopen(_open_plain(sp["ledger"], os.O_WRONLY | os.O_APPEND | os.O_CREAT, "실행 기록"), "ab") as f: f.write(ln + b"\n"); f.flush(); os.fsync(f.fileno())
    _fsync_dir(sp["dir"]); L = L + [ln]
    emit("CONFIRMGATELINE", len(L) - 1, ev["event"], sha(ln))      # 외부 실행 증거(⑧) — repair 의 expect_tail
    return L, state_write(sp, L, json.loads(ln))
def state_write(sp, L, last):
    S = {**{k: last[k] for k in IDK}, "state_dir": os.path.realpath(sp["dir"]), "dir_id": dir_id(sp["dir"]), "status": last["event"], "length": len(L), "tip": sha(L[-1]), "outputs": last["outputs"]}
    sb = json.dumps(S, ensure_ascii=False, sort_keys=True).encode("utf-8"); tmp = sp["state"] + ".tmp"
    if os.path.lexists(tmp):
        if os.path.islink(tmp) or not os.path.isfile(tmp): no("상태 임시 파일이 링크 · 일반 파일 아님")
        os.remove(tmp)                                   # 앞선 중단의 잔여(내용은 쓰지 않은 상태 후보일 뿐)
    with os.fdopen(_open_plain(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, "상태 임시 파일"), "wb") as f: f.write(sb); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, sp["state"]); _fsync_dir(sp["dir"]); emit("CONFIRMGATESTATE", sha(sb)); return sha(sb)

# ── 메타 검사(arm · run_gate 공통 · 쓰기 0) ──
def _meta(root, purpose, expect, env, now):
    env = os.environ if env is None else env
    if purpose not in PURPOSE: no(f"목적 {purpose!r}")
    if not isinstance(expect, dict): no("외부 기대값 형식")
    for k in ("manifest", "receipt", "sealed"): hx(expect.get(k), f"외부 기대 해시 {k}")
    if not (isinstance(expect.get("image"), str) and IMG.fullmatch(expect["image"])): no("외부 기대 image digest 형식")
    if env.get("R1_CONFIRM_INTENT") != purpose: no("추가 의도 표시(R1_CONFIRM_INTENT) 없음 · 다름")
    nd = now_dt(now); sn = {}
    for k, rel in (("protocol", "protocol.md"), ("manifest", "freeze-manifest.json"), ("receipt", "approval-receipt.json"), ("sealed", "sealed-registry.json")):
        sn[k] = snap(root, rel)
    for k in ("manifest", "receipt", "sealed"):
        if sn[k]["sha256"] != expect[k]: no(f"{k} 해시가 외부 기대 해시와 다름")
    S0 = sjson(sn["sealed"]["bytes"]); sds = check_sealed(S0, purpose)
    M = sjson(sn["manifest"]["bytes"])
    if not isinstance(M, dict) or sn["protocol"]["sha256"] != M.get("protocol_sha256"): no("protocol 해시가 manifest 와 다름")
    roles, st = check_manifest(M, purpose, sds); check_outputs_decl(M["outputs"], root)
    Rc = sjson(sn["receipt"]["bytes"]); check_receipt(Rc, purpose, sn["protocol"]["sha256"], sn["manifest"]["sha256"], M["frozen_at"], nd)
    if M["runtime"]["image_digest"] != expect["image"]: no("실행 image digest 가 manifest 와 다름")
    if M["runtime"]["packages_sha256"] != measure_packages(): no("실행 중인 패키지 목록이 manifest 와 다름")
    arts = {}
    for r, a in roles.items():
        s_ = snap(root, a["path"])
        if s_["sha256"] != a["sha256"]: no(f"artifact {r} 해시 불일치")
        arts[r] = s_
    check_artifact_aliases(arts, M["shared_roles"]); sn.update({"art:" + r: s_ for r, s_ in arts.items()})
    for k, s_ in check_selectors(root, arts).items(): sn[k] = s_
    check_roles(sn["art:fit-cal-assignment"]["bytes"], M["cal"], S0)
    check_inventory(sn["art:inventory"]["bytes"], M["dataset"])
    if purpose in CORR: sn.update(check_correction(root, purpose, arts, Rc))
    for s_ in sn.values(): s_["root"] = root
    return sn, M, st
def check_correction(root, purpose, arts, Rc):
    """⑭ — 정정 목적의 부모 결속(읽기 전용). 반환 {"corr:descriptor": snap}(실행 identity 에 함께 결속)."""
    c = CORR[purpose]; ds = snap(root, c["descriptor"])
    pr = sjson(arts["preprocess"]["bytes"])
    if not isinstance(pr, dict) or not isinstance(pr.get("files"), dict) or pr["files"].get(c["descriptor"]) != ds["sha256"]: no("정정 descriptor 가 preprocess 역할 설명 파일에 full sha 로 결속되지 않음")
    D = sjson(ds["bytes"]); keys(D, CORR_TOP, "정정 descriptor")
    if D["schema"] != "r1-correction-1" or D["child_purpose"] != purpose: no("정정 descriptor schema · 자식 목적")
    for k in ("failure", "conflict", "rule", "limits", "diagnostics"):
        if not isinstance(D[k], dict) or not D[k]: no(f"정정 descriptor {k} 칸")
    P = D["parent"]; keys(P, CORR_PARENT, "정정 descriptor parent")
    if P["purpose"] != c["parent"]: no("정정 descriptor 의 부모 목적이 고정값과 다름")
    for k in ("state_sha256", "ledger_sha256", "ledger_tip", "manifest_sha256", "receipt_sha256", "sealed_sha256"): hx(P[k], f"parent.{k}")
    text(P["run_id"], "parent.run_id"); text(P["root"], "parent.root"); text(P["error_reason"], "parent.error_reason")
    if P["last_event"] != "error": no("부모 마지막 사건이 error 가 아님(정정 대상 아님)")
    if P["run_id"] not in Rc["user_confirmation"]: no("사용자 확정 문구에 부모 run_id 가 없음(정정판 확정이 아님)")
    sp = state_paths(P["purpose"], P["root"])
    with StateLock(sp):                                                    # 부모가 진행 중이면 잠금 실패로 거부 · 읽기만 한다
        sb = read_plain(sp["state"], "부모 상태 파일")
        if sha(sb) != P["state_sha256"]: no("부모 상태 파일 해시가 descriptor 와 다름(부모가 바뀜)")
        lb = read_plain(sp["ledger"], "부모 실행 기록")
        if sha(lb) != P["ledger_sha256"]: no("부모 실행 기록 해시가 descriptor 와 다름(부모가 바뀜)")
        if not lb.endswith(b"\n"): no("부모 실행 기록 끝 손상")
        E, tip = chain(lb.splitlines()); check_events(E, P["purpose"])
        if tip != P["ledger_tip"]: no("부모 실행 기록 끝 digest 가 descriptor 와 다름")
        if E[-1]["event"] != "error" or any(e["event"] == "done" for e in E): no("부모 실행이 error 로 끝나지 않았거나 완료 기록이 있음")
        if E[-1]["reason"] != P["error_reason"]: no("부모 error 사유가 descriptor 와 다름")
        S = sjson(sb); keys(S, SKEYS, "부모 상태")
        if S["status"] != "error" or S["length"] != len(E) or S["tip"] != tip: no("부모 상태가 실행 기록과 다름")
        e0 = E[0]
        if (e0["run_id"], e0["manifest_sha256"], e0["receipt_sha256"], e0["sealed_sha256"], e0["root"]) != (P["run_id"], P["manifest_sha256"], P["receipt_sha256"], P["sealed_sha256"], P["root"]): no("부모 실행 identity 가 descriptor 와 다름")
    return {"corr:descriptor": ds}
def check_selectors(root, arts):
    """⑬ — 반환: {"sel:container": 컨테이너 snap}(실행 identity 에 함께 결속 · 끝까지 identity_ok 대상)."""
    D, C = {}, {}
    for r, key in SEL_PAIR.items():
        d = sjson(arts[r]["bytes"])
        keys(d, ["schema", "role", "container", "selector", "member", "sibling", "계약"], f"선택자 {r}")
        if d["schema"] != "r1-model-selector-1" or d["role"] != r: no(f"선택자 {r} schema · 역할")
        keys(d["selector"], ["type", "key"], f"선택자 {r}.selector"); keys(d["container"], ["path", "sha256"], f"선택자 {r}.container"); keys(d["member"], ["type", "sha256", "구성"], f"선택자 {r}.member")
        if d["selector"] != {"type": "dict-key", "key": key}: no(f"선택자 {r} 키가 고정값({key})과 다름")
        if d["sibling"] != [x for x in SEL_PAIR if x != r][0]: no(f"선택자 {r} sibling")
        hx(d["container"]["sha256"], f"선택자 {r} 컨테이너"); hx(d["member"]["sha256"], f"선택자 {r} member")
        ap = arts[r]["path"].split("/")
        if len(ap) < 4 or ap[-2] != "selectors" or ap[-3] != "frozen" or ap[-1] != f"{r}.json": no(f"선택자 {r} 위치 규칙(<base>/frozen/selectors/{r}.json)")
        crel = posixpath.normpath(posixpath.join("/".join(ap[:-3]), d["container"]["path"]))
        cs = snap(root, crel)
        if cs["sha256"] != d["container"]["sha256"]: no(f"선택자 {r} 컨테이너 sha 불일치")
        D[r] = d; C[r] = cs
    a, b = (D[r] for r in SEL_PAIR)
    if C["L2-head"]["path"] != C["L2m-head"]["path"] or a["container"]["sha256"] != b["container"]["sha256"]: no("선택자 두 역할의 컨테이너가 다름")
    if a["member"]["sha256"] == b["member"]["sha256"]: no("선택자 두 역할이 같은 하위 객체(member sha)")
    csha = a["container"]["sha256"]
    for r, s_ in arts.items():
        if r in MODEL_ROLES and r not in SEL_PAIR and s_["sha256"] == csha: no(f"모델 역할 {r} 가 선택자 컨테이너와 같은 실체 — 공유 예외는 L2 쌍에만")
    H = pickle.loads(C["L2-head"]["bytes"])
    if not isinstance(H, dict): no("선택자 컨테이너가 dict 가 아님")
    for r, key in SEL_PAIR.items():
        if key not in H: no(f"선택자 컨테이너에 키 {key} 없음")
        o = H[key]; ms = sha(pickle.dumps(o, protocol=4)); comp = [type(x).__name__ for x in o] if isinstance(o, tuple) else None
        if ms != D[r]["member"]["sha256"] or type(o).__name__ != D[r]["member"]["type"] or comp != D[r]["member"]["구성"]: no(f"선택자 {r} member sha · 형 · 구성 불일치")
    return {"sel:container": C["L2-head"]}
def _ts(now): return now if now is not None else datetime.now(timezone.utc).replace(microsecond=0).isoformat()

# ── 초기화(개방 전 한 번 · 실행과 분리) ──
def arm(root, purpose, expect, env=None, now=None):
    """메타 검사를 모두 통과한 동결 묶음에 대해 목적별 상태를 한 번만 만든다(armed). 이미 상태 · 기록이 있으면 거부(자동 복구 없음).
    반환: {"상태 sha256": … · "run_id": …} — 사람이 이 해시를 run_gate 의 외부 기대 상태로 넘긴다."""
    sn, M, st = _meta(root, purpose, expect, env, now)
    sp = state_paths(purpose, root)
    if os.path.lexists(sp["state"]) or os.path.lexists(sp["ledger"]): no("이 목적은 이미 초기화됨(재초기화는 자동으로 하지 않음 · 명시적 기술 복구 대상)")
    if any_output_exists(M["outputs"]): no("기대 산출이 이미 있음(초기화 전 · 이전 실행 흔적)")
    with StateLock(sp, create=True):
        if os.path.lexists(sp["state"]) or os.path.lexists(sp["ledger"]): no("이 목적은 이미 초기화됨")
        for k, s_ in sn.items():
            if not identity_ok(s_): no(f"검사 뒤 파일 변경 {k}")
        man, rc, sl = sn["manifest"]["sha256"], sn["receipt"]["sha256"], sn["sealed"]["sha256"]; ts = _ts(now)
        rid = sha((man + rc + sl + ts).encode())[:16]
        ev = {"run_id": rid, "purpose": purpose, "manifest_sha256": man, "receipt_sha256": rc, "sealed_sha256": sl, "root": os.path.realpath(root), "event": "armed", "reason": None, "ts": ts, "outputs": None}
        _, ssha = ledger_append(sp, [], ev)
    return {"상태": "초기화(armed)", "run_id": rid, "상태 sha256": ssha, "정책 상태": st}

# ── 명시적 기술 복구(기록이 상태보다 한 줄 앞설 때만) ──
def _manifest_outputs(root, man_sha):
    s_ = snap(root, "freeze-manifest.json")
    if s_["sha256"] != man_sha: no("repair: 평가 root 의 manifest 가 초기화 때와 다름")
    M = sjson(s_["bytes"])
    if not isinstance(M, dict) or "outputs" not in M: no("repair: manifest outputs 없음")
    check_outputs_decl(M["outputs"], root); return M["outputs"]
def repair(root, purpose, expect_state, reason, expect_tail=None, expect=None, env=None, now=None):
    """기록 append 와 상태 교체 사이 중단만 고친다(데이터 · loader 없음). 미반영 끝 줄은 **외부 실행 증거**(`CONFIRMGATELINE` digest = expect_tail)와 같아야 한다(⑧).
    상태가 있으면: 상태(외부 기대 해시)가 기록 앞 n 줄과 맞고 기록이 정확히 한 줄 더 · done 이면 산출 공통 검사 · 미완료면 완료 영수증 없음(⑩).
    상태가 없으면(arm 중단 ⑪): expect(manifest · receipt · sealed · image) 메타 검사 전체 + armed 1줄 identity · run_id 재계산 · 기대 산출 부재일 때만 상태를 만든다."""
    if reason not in TECH_REASONS: no(f"repair 사유 {reason!r} 는 기술 장애가 아님")
    if purpose not in PURPOSE: no(f"목적 {purpose!r}")
    hx(expect_tail, "끝 줄 외부 증거(실행 로그 CONFIRMGATELINE digest)"); sp = state_paths(purpose, root)
    if not os.path.lexists(sp["state"]):
        if expect is None: no("상태 없음 — arm 중단 메타 복구는 외부 기대 해시(manifest · receipt · sealed · image) 가 필요")
        if expect_state is not None: no("상태 없음인데 외부 기대 상태 해시가 주어짐")
        sn, M, st = _meta(root, purpose, expect, env, now)
        with StateLock(sp):
            if os.path.lexists(sp["state"]): no("repair 중 상태가 생김(경쟁)")
            L = ledger_raw(sp); E, _ = chain(L)
            if len(E) != 1 or E[0].get("event") != "armed": no("메타 복구 조건 아님(기록이 armed 1줄이어야 함)")
            if sha(L[-1]) != expect_tail: no("끝 줄 digest 가 외부 실행 증거와 다름")
            check_events(E, purpose); e = E[0]; man, rc, sl = sn["manifest"]["sha256"], sn["receipt"]["sha256"], sn["sealed"]["sha256"]
            if (e["manifest_sha256"], e["receipt_sha256"], e["sealed_sha256"], e["root"]) != (man, rc, sl, os.path.realpath(root)): no("armed 줄 identity 가 지금 메타 검사 묶음과 다름")
            if e["run_id"] != sha((man + rc + sl + e["ts"]).encode())[:16]: no("armed run_id 재계산 불일치")
            if any_output_exists(M["outputs"]): no("기대 산출이 이미 있음(arm 중단 메타 복구 거부)")
            for k, s_ in sn.items():
                if not identity_ok(s_): no(f"검사 뒤 파일 변경 {k}")
            return {"상태": "repair(상태 없음 → armed · 메타 복구)", "run_id": e["run_id"], "상태 sha256": state_write(sp, L, e)}
    hx(expect_state, "외부 기대 상태 해시")
    with StateLock(sp):
        if not os.path.lexists(sp["state"]): no("상태 없음 — repair 대상 아님")
        sb = read_plain(sp["state"], "상태 파일")
        if sha(sb) != expect_state: no("상태 파일 해시가 외부 기대 상태와 다름")
        S = sjson(sb); keys(S, SKEYS, "상태")
        if S["state_dir"] != os.path.realpath(sp["dir"]) or S["dir_id"] != dir_id(sp["dir"]): no("상태 폴더 identity 가 초기화 때와 다름")
        L = ledger_raw(sp); E, _ = chain(L)
        if len(E) != S["length"] + 1 or chain(L[:-1])[1] != S["tip"]: no("repair 조건 아님(기록이 상태보다 정확히 한 줄 앞서야 함)")
        check_events(E, purpose); last = E[-1]
        for k in IDK:
            if S[k] != last[k]: no(f"repair: 상태 identity 와 기록이 다름({k})")
        if S["root"] != os.path.realpath(root): no("repair: 다른 평가 root")
        if sha(L[-1]) != expect_tail: no("끝 줄 digest 가 외부 실행 증거와 다름(미반영 끝 줄 변조 · 증거 없음 → 명시적 기술 복구)")
        OD = _manifest_outputs(root, S["manifest_sha256"])
        if last["event"] == "done": verify_outputs(last["outputs"], OD)
        elif complete_exists(OD): no("완료 영수증이 있는데 미반영 끝 줄이 완료가 아님 — 자동 복구 금지 · 명시적 기술 복구")
        return {"상태": f"repair({S['status']} → {last['event']})", "상태 sha256": state_write(sp, L, last)}

# ── gate ──
def run_gate(root, purpose, expect, loader, env=None, resume_reason=None, now=None, dry=False):
    """expect = {"manifest", "receipt", "sealed": hex · "image": "sha256:<hex>" · "state": hex(arm · 직전 호출이 돌려준 상태 해시)} (외부 고정).
    loader(view, ctx) 는 모든 검사 뒤 정확히 1회 · {"outputs": [절대 경로 …]} 를 돌려줘야 한다. dry=True: 검사만(쓰기 · 잠금 · loader 없음). 상태가 없으면 항상 거부."""
    if not isinstance(expect, dict): no("외부 기대값 형식")
    hx(expect.get("state"), "외부 기대 상태(arm 이 돌려준 hex · 첫 실행도 absent 아님)")
    sn, M, st = _meta(root, purpose, expect, env, now)
    sp = state_paths(purpose, root); man, rc, sl = sn["manifest"]["sha256"], sn["receipt"]["sha256"], sn["sealed"]["sha256"]; OD = M["outputs"]
    def verdict():
        E, S, L = state_load(sp, purpose, root, expect["state"], OD); act, rid = decide(S, man, rc, sl, resume_reason)
        if act == "새 실행" and any_output_exists(OD): no("기대 산출이 이미 있음(새 실행 전 · 이전 실행 흔적)")
        if act == "재개" and complete_exists(OD): no("완료 영수증이 있는데 기록은 미완료 — 자동 재실행 금지 · 명시적 기술 복구")
        return E, S, L, act, rid
    if dry:
        E, S, L, act, rid = verdict()
        if act == "기존 산출": verify_outputs(S["outputs"], OD); return {"상태": "기존 산출 반환(새 판정 없음)", "run_id": rid, "산출": S["outputs"], "정책 상태": st}
        for k, s_ in sn.items():
            if not identity_ok(s_): no(f"검사 뒤 파일 변경 {k}")
        return {"상태": f"dry 통과({act})", "run_id": rid, "정책 상태": st}
    with StateLock(sp):
        E, S, L, act, rid = verdict()
        if act == "기존 산출":
            verify_outputs(S["outputs"], OD); return {"상태": "기존 산출 반환(새 판정 없음)", "run_id": rid, "산출": S["outputs"], "정책 상태": st, "상태 sha256": expect["state"]}
        for k, s_ in sn.items():
            if not identity_ok(s_): no(f"검사 뒤 파일 변경 {k}")
        base = {k: S[k] for k in IDK}
        L, ssha = ledger_append(sp, L, {**base, "event": "start" if act == "새 실행" else "resume", "reason": resume_reason, "ts": _ts(now), "outputs": None})
        view = {k: {"path": v["path"], "sha256": v["sha256"], "bytes": v["bytes"]} for k, v in sn.items()}
        try:
            out = loader(view, {"run_id": rid, "정책 상태": st, "manifest": M, "outputs": OD}); O = output_manifest(out, OD)
        except Exception as e:
            L, ssha = ledger_append(sp, L, {**base, "event": "error", "reason": type(e).__name__, "ts": _ts(now), "outputs": None})
            try: e.confirm_gate_state = ssha                  # 예외 경로에서도 새 상태 해시를 호출자에게(⑫ · 표준 오류에도 CONFIRMGATESTATE)
            except Exception: pass
            raise
        L, ssha = ledger_append(sp, L, {**base, "event": "done", "reason": None, "ts": _ts(now), "outputs": O})
        return {"상태": act, "run_id": rid, "정책 상태": st, "결과": out, "산출": O, "상태 sha256": ssha}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["dry", "arm", "repair"]); ap.add_argument("--root", required=True); ap.add_argument("--purpose", required=True)
    for k in ("manifest", "receipt", "sealed", "image"): ap.add_argument(f"--expect-{k}")
    ap.add_argument("--expect-state"); ap.add_argument("--resume-reason"); ap.add_argument("--reason"); ap.add_argument("--expect-tail"); a = ap.parse_args()
    # dry = 검사만 · arm = 개방 전 초기화 한 번 · repair = 기록/상태 사이 중단 복구. 내용 로더는 확인 실행기(confirm-runner)만 run_gate(..., loader=...) 로 넘긴다.
    ex = {"manifest": a.expect_manifest, "receipt": a.expect_receipt, "sealed": a.expect_sealed, "image": a.expect_image, "state": a.expect_state}
    try:
        if a.mode == "dry": print(run_gate(a.root, a.purpose, ex, None, resume_reason=a.resume_reason, dry=True))
        elif a.mode == "arm": print(arm(a.root, a.purpose, ex))
        else:
            meta = {k: ex[k] for k in ("manifest", "receipt", "sealed", "image")} if a.expect_manifest else None
            print(repair(a.root, a.purpose, a.expect_state, a.reason, a.expect_tail, expect=meta))
    except GateReject as e: print("CONFIRMGATEREJECT", e); raise SystemExit(3)
