# -*- coding: utf-8 -*-
"""l2_dump — 기존 2안(L2 · VAP + LLM) 실시간 재생 1단계: 판단 시점별 "최근 20초 전체 도착 글" 재구성(71517 · 확인용 아님).
사용(phd-vap1-snap · /work vap1 · /pkg · /out online(읽기) · /st 출력): python3 -I l2_dump.py
- 실행기(online/runner_hold_v0x.py · fixed slot)와 **같은 방식**으로 채널별 TextState 를 만든다: ds(cal = /out/cal/ds.jsonl · holdout2 = /out/h2run/ds.jsonl) ·
  ASR(cal = /out/cal/S2_asr.jsonl · holdout2 = /out/h2fx/S2_asr.jsonl — onprep 원 tick 경로) · 청크 done = max(e, cm.ready_time(e), 직전 done) · 토큰 (누적 프레임, 문자열, 확신도).
- 판단 시점 t(ticks.jsonl 의 모든 tick · 보류 포함 · 시각 순)마다 지금 화자 u = ob.cur(t) 의 TextState.query(t) → 8어절 글 · 메타 4 · 그리고 같은 상태의
  20초 창 전체 어절로 full = clean(" ".join(...)) — 오프라인 특징 추출 `text_states` 의 full 과 같은 정의(완료 청크 토큰만 · 20초 창 · clean).
- **전수 대조(불일치 0 이어야 통과)**: onprep tick 의 6특징이 있는 행에서 메타 4(확신도 · 글 나이 · log1p(어절 수) · 처리 나이)가 재구성 메타와 같아야 한다.
  또 full 의 마지막 8어절 = 8어절 글(같은 상태에서 나왔다는 일관성). TextState 는 받은 청크 토큰을 덧붙이기만 하고(마지막 어절에 토큰이 붙는 것 외에) 과거 어절을 고치지 않으므로
  사후 정정은 구조상 없다 — 시각별 full 의 접두 관계를 따로 검사하지는 않았다(한계로 기록).
- 고유 full 글을 기존 합본(`/work/base12/union_texts.jsonl` f7443fd1 · 점수 `scores_all.jsonl` bfed3ce7)과 **글자 그대로** 맞춰 재사용 · 나머지는 새 id(10,000,000 부터)로 채점 목록에.
산출 /st/l2/tick_text.jsonl(src · piece · 무음 · tick 순번 → full id · 빈 글 · 메타) · /st/l2/new_texts.jsonl({id, text}) · /st/l2/dump.json(수 · 대조 결과 · 해시)"""
import sys, os, json, re, hashlib, collections
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
sys.path.insert(0, "/pkg"); sys.path.insert(0, "/out/fx")
from turnjudge.features import TextState, clean, CTX
from state import Commit, Observed, frames_from_runs
FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
P_ON, _, _ = F["load"](); POL = F["POL"]; OP = {(P["src"], P["piece"]): P for P in P_ON}
os.makedirs("/st/l2", exist_ok=True)
DSP = {"cal": "/out/cal/ds.jsonl", "holdout2": "/out/h2run/ds.jsonl"}; ASRP = {"cal": "/out/cal/S2_asr.jsonl", "holdout2": "/out/h2fx/S2_asr.jsonl"}
DS = {}; AS = collections.defaultdict(dict)
for src in DSP:
    for l in open(DSP[src], encoding="utf-8"): r = json.loads(l); DS[(src, r["piece"])] = r
    for l in open(ASRP[src], encoding="utf-8"): c = json.loads(l); AS[(src, c["piece"])][int(c["spk"])] = c
U = {}
for l in open("/work/base12/union_texts.jsonl", encoding="utf-8"): r = json.loads(l); U[r["text"]] = r["id"]
NEW = {}; nid = 10_000_000; st = collections.Counter(); fo = open("/st/l2/tick_text.jsonl", "w", encoding="utf-8")
for l in open("/st/ticks.jsonl", encoding="utf-8"):
    r = json.loads(l); key = (r["src"], r["piece"]); d = DS[key]; cm = Commit(d["chunk_end"], d["chunk_frames"]); ob = Observed(frames_from_runs(d["act"], cm.n), cm, fixed=True)
    TS = {}
    for c in ob.slots:
        rec = AS[key].get(c)
        if rec is None: TS[c] = None; continue
        s_ = TextState(); tb = collections.defaultdict(list); dprev = 0.0
        for tk in rec["tokens"]: tb[int(tk[1])].append((tk[0], tk[4], tk[5]))
        for k, ck in enumerate(rec["chunks"]):
            e = float(ck[0]); dn = max(e, cm.ready_time(e), dprev); dprev = dn; s_.feed_chunk(e, dn, tb.get(k, []))
        TS[c] = s_
    P = OP[key]
    out = []
    for j, T, H in r["sil"]:
        S = P["sil"][POL][j]
        if len(S["t"]) != len(T) or not np.allclose(S["t"], T): raise SystemExit(f"L2STOP tick 시각 불일치 {key} {j}")
        row = []
        for q, t in enumerate(T):
            u = ob.cur(t); ts = TS.get(u)
            if ts is None: row.append(None); st["글 상태 없음"] += 1; continue
            txt, meta, mxd = ts.query(t); w = [x for x in ts.W if x[1] >= t - CTX and x[2]]; full = clean(" ".join(x[2] for x in w))
            last8 = clean(" ".join(x[2] for x in w[-8:]))
            if last8 != txt: raise SystemExit(f"L2STOP 8어절 접두 불일치 {key} {j} {q}")
            x6 = S["X"][q]
            if np.isfinite(x6).all():
                st["대조 행"] += 1
                if not np.allclose(x6[2:6], meta, atol=1e-6): st["메타 불일치"] += 1
            if not full: fid = None; st["빈 글"] += 1
            elif full in U: fid = U[full]; st["재사용"] += 1
            else:
                if full not in NEW: NEW[full] = nid; nid += 1
                fid = NEW[full]; st["새 글 tick"] += 1
            row.append([fid, int(not full)])
        out.append([j, row])
    fo.write(json.dumps({"src": r["src"], "piece": r["piece"], "p": out}) + "\n")
fo.close()
if st["메타 불일치"]: raise SystemExit(f"L2STOP 메타 불일치 {st['메타 불일치']}/{st['대조 행']}")
with open("/st/l2/new_texts.jsonl", "w", encoding="utf-8") as fo:
    for t, i in sorted(NEW.items(), key=lambda kv: kv[1]): fo.write(json.dumps({"id": i, "text": t}, ensure_ascii=False) + "\n")
info = {"script": fsha(os.path.abspath(__file__)), "union sha": fsha("/work/base12/union_texts.jsonl")[:16], "ticks sha": fsha("/st/ticks.jsonl")[:16], "수": dict(st), "새 고유 글": len(NEW),
        "새 글 길이 분위(자)": [int(x) for x in np.percentile([len(t) for t in NEW] or [0], [50, 95, 100])]}
json.dump(info, open("/st/l2/dump.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("L2DUMPDONE", json.dumps(info, ensure_ascii=False), flush=True)
