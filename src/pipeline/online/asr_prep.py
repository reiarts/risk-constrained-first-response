# -*- coding: utf-8 -*-
"""online.asr_prep — slot 마스크 ASR 의 입력 준비(h2_asr 와 같은 형식 · 모델·규칙 그대로).
  S2: slot 두 채널의 확정 프레임 구간(diar_stream · first-decision 이라 최종 = 온라인) → 분리꼴 json · 두 채널 모두 계산 대상.
  S1: 원 F 구간(기준 S0 와 같은 마스크 내용) · slot 이 S0 상위 2 화자에 들면 S0 산출(tokens·chunks e·n)을 재사용 · 아니면 계산 대상.
      재사용 여부는 입력 동치(같은 화자 번호 = 같은 마스크 내용 · 처음부터 한 번 소비 · 같은 모델·초기 상태)로만 정한다. done 은 실행기가 새로 계산.
  slot 2개 미만 조각은 대상이 아니다(실행기에서 무응답 · 분모에 남음).
출력(출력 폴더): diar_like.json · need.jsonl(h2_asr 스트림꼴) · reuse.jsonl(S0 채널 줄 그대로) · prep.json(수 · 해시)
환경 변수: ON_FDIAR(기본 /work/h2/diar_holdout2.json) · ON_S0STREAM(기본 /work/h2/stream_holdout2.jsonl) · ON_S0ASR(기본 /work/h2/asr_holdout2.jsonl · none 이면 재사용 안 함)
사용(phd-vap1-snap · CPU): python3 asr_prep.py /work <S1|S2> <diar_stream jsonl> <조각 목록 json> <출력 폴더>
"""
import json, os, sys, hashlib, collections
W, COND, DS, LIST, OD = sys.argv[1:6]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIXED = os.environ.get("ON_FIXED_SLOT") == "1"  # 고정 slot 대조 · 기본 꺼짐
from state import Commit, Observed, frames_from_runs, frames_from_segments  # noqa: E402
os.makedirs(OD, exist_ok=True)
DSR = {json.loads(l)["piece"]: json.loads(l) for l in open(DS, encoding="utf-8")}
FD = json.load(open(os.environ.get("ON_FDIAR", f"{W}/h2/diar_holdout2.json")))["full"] if COND == "S1" else None
S0A = os.environ.get("ON_S0ASR", f"{W}/h2/asr_holdout2.jsonl"); TOP = {}; S0L = {}
if COND == "S1" and S0A != "none":
    for l in open(os.environ.get("ON_S0STREAM", f"{W}/h2/stream_holdout2.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if "spk" in r: TOP[r["piece"]] = [int(s) for s in r["spk"]]
pieces = json.load(open(LIST, encoding="utf-8")); st = collections.Counter(); dl = {}; need = []; want = set()
for pc in sorted(pieces):
    r = DSR[pc]; cm = Commit(r["chunk_end"], r["chunk_frames"])
    act = frames_from_runs(r["act"], cm.n) if COND == "S2" else frames_from_segments(FD.get(pc, []), r["D"])
    ob = Observed(act, cm, fixed=FIXED); st["조각"] += 1
    if len(ob.slots) < 2: st["slot 미형성(대상 아님)"] += 1; continue
    if COND == "S2":
        dl[pc] = [[a, b, c] for c in ob.slots for a, b in ob.segments(c)]; nd = list(ob.slots)
    else:
        dl[pc] = [[float(a), float(b), int(s)] for a, b, s in FD.get(pc, [])]
        nd = [c for c in ob.slots if c not in TOP.get(pc, [])]
        for c in ob.slots:
            if c in TOP.get(pc, []): want.add((pc, c))
    st["채널 계산"] += len(nd); st["채널 재사용 후보"] += 2 - len(nd)
    if nd: need.append({"piece": pc, "split": f"online_{COND}", "spk": nd, "rows": []})
nre = 0
with open(f"{OD}/reuse.jsonl", "w", encoding="utf-8") as fo:
    if want:
        for l in open(S0A, encoding="utf-8"):
            r = json.loads(l)
            if (r["piece"], int(r["spk"])) in want: fo.write(l if l.endswith("\n") else l + "\n"); want.discard((r["piece"], int(r["spk"]))); nre += 1
for pc, c in sorted(want):  # 상위 2 에 들었는데 S0 산출이 없으면 계산으로 돌린다(기록)
    st["재사용 실패 → 계산"] += 1; st["채널 계산"] += 1
    hit = [x for x in need if x["piece"] == pc]
    if hit: hit[0]["spk"].append(c)
    else: need.append({"piece": pc, "split": f"online_{COND}", "spk": [c], "rows": []})
st["채널 재사용"] = nre
json.dump({"full": dl}, open(f"{OD}/diar_like.json", "w"))
with open(f"{OD}/need.jsonl", "w", encoding="utf-8") as fo:
    for x in need: fo.write(json.dumps(x) + "\n")
info = {"조건": COND, **dict(st), "need 조각": len(need), "script sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "diar_stream sha256": hashlib.sha256(open(DS, "rb").read()).hexdigest()[:16]}
json.dump(info, open(f"{OD}/prep.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("ASRPREPDONE", json.dumps(info, ensure_ascii=False))
