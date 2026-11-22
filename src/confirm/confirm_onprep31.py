# -*- coding: utf-8 -*-
"""confirm_onprep31 — 71631 전이 측정의 onprep(확인 실행기 71631 판).
규칙은 `w71631_eval.py`(정정본 ec837e2a · 원 0cc9c3cf 에 평가 창 없음 처리만 추가)의 `build31` 을 **원본 sha 를 확인한 뒤 그대로** 쓴다(경로 상수 D 치환 1곳만 · 치환 횟수 확인 · 치환 뒤 sha 기록).
  사건 v2 · 음성 끝 −0.5 초 뒤 사건 제외 · 유효 시간 창 [첫 발화 시작, min(마지막 발화 끝, 음성 끝 − 0.5)] · 창 밖 tick 은 지우지 않고 세지만 않음 ·
  발화 구간 = 라벨 발화 합집합 − 발화 안 쉼 · 정렬 의심 = |이동| ≥ 0.4 또는 |배율 − 1| ≥ 0.01(비유한도 의심).
평가 가능성: 조각마다 평가 창 있음/없음 · 없음 목록(D · w0 · w1)을 기록 · 출력 json 의 "평가 가능성" 칸(보고서가 그대로 공개).
판: 주 = 사건 v2 · 유효 전체 창 · 맞장구 의심 포함 / 고정 보조(각각) = 정렬 의심 제외 · 맞장구 의심 shift 제외(교집합 판은 만들지 않음).
성분: inventory 의 파일 → 성분 대응(성분 안 최소 화자 ID)이 기준 — build31 의 라벨 성분(zip 순서 union 뿌리)과 **분할이 같은지** 확인한 뒤 이름을 바꾼다.
사용(phd-vap1-snap · /out 동결 code/out): python3 -I confirm_onprep31.py <w71631_eval.py> <prep 폴더> <part> <ticks.jsonl> <inventory json> <출력 pkl>
  prep 폴더 = pieces_<part>.json · audio_<part>.json · align_<part>.json · intra_<part>.json · events_<part>.v2.jsonl · lab/ 를 담은 폴더(w71631_prep · align 산출)."""
import sys, os, json, pickle, hashlib, collections, tempfile
EV, PREP, PART, TICKS, INV, OUT = sys.argv[1:7]
EVAL_SHA = "ec837e2a05e02741f54440059330963d623a1f088237fdcd8243196d6e10f609"          # 정정본(원 0cc9c3cf · 평가 창 없음 처리 추가)
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("ONPREP31STOP", m, flush=True); sys.exit(2)
if os.path.exists(OUT): stop("출력이 이미 있음")
if PART not in ("탐색", "확인"): stop(f"part {PART}")
src = open(EV, encoding="utf-8").read()
if hashlib.sha256(src.encode("utf-8")).hexdigest() != EVAL_SHA: stop("w71631_eval 원본 sha 다름")
cut = src.index('if os.environ.get("W71631_BUILDONLY") == "1":')
# 원본이 읽는 자리(D/...)를 한 폴더에 모은다(복사 아님 · 심볼릭 링크 · 쓰기 자리 eval/ 는 새 폴더)
W = tempfile.mkdtemp(prefix="w31_", dir=os.environ.get("TMPDIR", "/tmp"))
for f in (f"pieces_{PART}.json", f"audio_{PART}.json", f"align_{PART}.json", f"intra_{PART}.json", f"events_{PART}.v2.jsonl"):
    if not os.path.isfile(os.path.join(PREP, f)): stop(f"prep 산출 없음 {f}")
    os.symlink(os.path.realpath(os.path.join(PREP, f)), os.path.join(W, f))
os.symlink(os.path.realpath(os.path.join(PREP, "lab")), os.path.join(W, "lab")); os.makedirs(os.path.join(W, PART)); os.symlink(os.path.realpath(TICKS), os.path.join(W, PART, "ticks_x.jsonl"))
a = 'FX = "/out/fx/fdtx_v4.py"; D = "/w31"'
if src.count(a) != 1: stop("치환 자리 횟수")
pre = src[:cut].replace(a, f'FX = "/out/fx/fdtx_v4.py"; D = {W!r}')
G = {"__name__": "w71631_lib", "__file__": os.path.abspath(EV)}; _a = sys.argv
sys.argv = ["w71631_eval.py", "confirm31", PART]
if PART == "확인": os.environ["W71631_ALLOW_CONFIRM"] = "1"            # 원본의 확인용 막음은 등록 뒤 확인 실행기에서만 연다(gate 를 지난 실행기만 이 경로를 부름)
exec(compile(pre, os.path.abspath(EV), "exec"), G); sys.argv = _a
P31, ST = G["P31"], G["ST"]; P31b, STb = G["build31"](drop_bc=True)
inv = {r["file"]: r["component"] for r in json.load(open(INV, encoding="utf-8"))}
files = [P["piece"] for P in P31]
if sorted(files) != sorted(inv) or len(set(files)) != len(files): stop(f"조각 ≠ inventory 파일 · 빠짐 {len(set(inv) - set(files))} · 여분 {len(set(files) - set(inv))}")
def part_of(m): g = collections.defaultdict(set); [g[c].add(f) for f, c in m.items()]; return sorted(sorted(v) for v in g.values())
if part_of({P["piece"]: P["comp"] for P in P31}) != part_of(inv): stop("라벨 성분 분할 ≠ inventory 성분 분할")
for Ps in (P31, P31b):
    for P in Ps: P["라벨 성분"] = P["comp"]; P["comp"] = inv[P["piece"]]
VER = {"주(사건 v2 · 유효 전체 창 · 맞장구 의심 포함)": P31, "보조: 정렬 의심 제외": [P for P in P31 if not P["이동"]], "보조: 맞장구 의심 shift 제외": P31b}
NW = [P for P in P31 if P.get("평가 창") not in ("있음", "없음")]
if NW: stop(f"평가 창 표시 없는 조각 {len(NW)}")
AVAIL = {"입력 조각": len(P31), "성분": len({P["comp"] for P in P31}), "양의 평가 창 조각": sum(1 for P in P31 if P["평가 창"] == "있음"),
         "양의 평가 창 분 합": round(sum(P["min"] for P in P31 if P["평가 창"] == "있음"), 3), "평가 창 없음 조각": sum(1 for P in P31 if P["평가 창"] == "없음"),
         "평가 창 없음 목록": [{"조각": P["piece"], "성분": P["comp"], "음성 초": P["음성 초"], "w0": P["창"][0], "w1": P["창"][1], "참조 사건": len(P["refs"]), "분": P["min"],
                            "사유": "등록 정의상 평가 창 없음(유한 w1 ≤ w0 · 음성 선언 길이가 라벨 시각보다 짧음)"} for P in P31 if P["평가 창"] == "없음"],
         "해석": "평가 창 없음 조각은 입력 · 성분에 남고 참조 · 분 · 창 안 응답이 0 이다 — 정상 무응답 · 평가 성공이 아니며 원본 전체 시간 · 라벨의 성능을 평가한 결과가 아니다"}
if any(P["min"] != 0.0 or P["refs"] for P in P31 if P["평가 창"] == "없음"): stop("평가 창 없음 조각에 분 · 참조가 남음")
pickle.dump({"판": VER, "통계": {"주": ST, "맞장구 의심 제외 판": STb}}, open(OUT, "wb"), protocol=4)
info = {"script": fsha(os.path.abspath(__file__)), "w71631_eval": EVAL_SHA, "치환": {"원문": a, "횟수": 1, "치환 뒤 sha256": hashlib.sha256(pre.encode("utf-8")).hexdigest()},
        "part": PART, "입력 sha256": {"ticks": fsha(TICKS), "inventory": fsha(INV), **{f: fsha(os.path.join(PREP, f)) for f in (f"pieces_{PART}.json", f"audio_{PART}.json", f"align_{PART}.json", f"intra_{PART}.json", f"events_{PART}.v2.jsonl")}},
        "판": {k: {"조각": len(v), "성분": len({P["comp"] for P in v}), "shift": sum(1 for P in v for *_, lb in P["refs"] if lb == "shift"), "hold": sum(1 for P in v for *_, lb in P["refs"] if lb == "hold"),
                   "분": round(sum(P["min"] for P in v), 3), "정렬 의심 조각": sum(1 for P in v if P["이동"])} for k, v in VER.items()},
        "통계": {"주": ST, "맞장구 의심 제외 판": STb}, "평가 가능성": AVAIL, "출력 sha256": fsha(OUT)}
json.dump(info, open(OUT + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print("ONPREP31DONE", json.dumps(info["판"], ensure_ascii=False), flush=True)
