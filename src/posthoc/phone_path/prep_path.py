# -*- coding: utf-8 -*-
"""prep_path — P1 폰 판단 경로 입력 준비(개발 71517 · 묶음 12조각).
1. 조각별 외부 관측 JSON(path_<i>.json): D · chunk_end · chunk_frames · act(채널별 프레임 run) · ASR(채널별 청크 e · 토큰 [누적 프레임, 청크 번호, 조각 문자열, 확신도]).
   원 실행기(runner_hold_v0x.py · ON_FIXED_SLOT=1 · /out/cal|h2run/ds.jsonl · /out/cal|h2fx/S2_asr.jsonl)와 같은 원천.
2. 원음 float32(path_raw.f32 · 조각 순서대로 이어 붙임 · 보류 신호 RMS 용 · 커밋 금지) · 표본 수 path_n.txt.
3. 원 tick 참조(ref_ticks.jsonl · cont35 · 원 tick 파일 ticks_cal_x / ticks_h2_x 의 그 조각 줄 그대로).
4. 동결 F 모형 sha 확인(확인 동결 policies.json 의 F 모형 pkl == fce936… = F.json 내보내기 원본).
사용(phd-vap1-snap · /work · /out · /fz · /o): python3 -I prep_path.py
"""
import json, hashlib, os, collections
import numpy as np, soundfile as sf
W, O, FZ, OUT = "/work", "/out", "/fz", "/o"
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
BUN = json.load(open(f"{OUT}/bundle.json", encoding="utf-8"))["조각"]
SRC = {"cal": (f"{O}/cal/ds.jsonl", f"{O}/cal/S2_asr.jsonl", f"{O}/s32bon/ticks_cal_x.jsonl"), "holdout2": (f"{O}/h2run/ds.jsonl", f"{O}/h2fx/S2_asr.jsonl", f"{O}/s32bon/ticks_h2_x.jsonl")}
need = collections.defaultdict(set)
for p in BUN: need[p["src"]].add(p["piece"])
DS, AS, REF = {}, collections.defaultdict(dict), collections.defaultdict(list)
for s, (dsp, asp, tkp) in SRC.items():
    for l in open(dsp, encoding="utf-8"):
        r = json.loads(l)
        if r["piece"] in need[s]: DS[r["piece"]] = r
    for l in open(asp, encoding="utf-8"):
        c = json.loads(l)
        if c["piece"] in need[s]: AS[c["piece"]][int(c["spk"])] = c
    for l in open(tkp, encoding="utf-8"):
        if '"cont35"' not in l[:400]: continue
        r = json.loads(l)
        if r["piece"] in need[s] and r["pol"] == "cont35": REF[r["piece"]].append(r)
pol = json.load(open(f"{FZ}/policies.json", encoding="utf-8"))["정책"]; Fq = [q for q in pol if q["키"] == "F"][0]
fsh = fsha(f"{FZ}/models/{Fq['모형 pkl']}"); assert fsh == "fce936cbbae77a41f0ab9215553c227dabddb3241722007ed1fd03c28b604069", ("F sha", fsh)
assert abs(Fq["θ"] - 0.27994) < 1e-12, Fq["θ"]
fo = open(f"{OUT}/path_raw.f32", "wb"); ns = []; info = []; fr = open(f"{OUT}/ref_ticks.jsonl", "w", encoding="utf-8")
for i, p in enumerate(BUN):
    pc = p["piece"]; r = DS[pc]
    x, sr = sf.read(f"{W}/train71517/wav/{pc}.wav", dtype="float32"); x = x[:, 0] if x.ndim > 1 else x; assert sr == 16000
    fo.write(x.astype("<f4").tobytes()); ns.append(len(x))
    asr = {}
    for c, rec in AS[pc].items():
        asr[str(c)] = {"chunks": [float(ck[0]) for ck in rec["chunks"]], "tokens": [[int(tk[0]), int(tk[1]), str(tk[4]), float(tk[5])] for tk in rec["tokens"]]}
    J = {"piece": pc, "D": float(r["D"]), "chunk_end": [float(v) for v in r["chunk_end"]], "chunk_frames": [int(v) for v in r["chunk_frames"]],
         "act": {str(c): [[int(a), int(b)] for a, b in rr] for c, rr in r["act"].items()}, "asr": asr}
    json.dump(J, open(f"{OUT}/path_{i}.json", "w", encoding="utf-8"), ensure_ascii=False)
    for rr in sorted(REF[pc], key=lambda q: q["sil"]): fr.write(json.dumps(rr, ensure_ascii=False) + "\n")
    info.append({"i": i, "piece": pc, "n": len(x), "asr 채널": sorted(asr.keys()), "act 채널": sorted(J["act"].keys()), "원 확인 무음": len(REF[pc]), "원 확인 tick": sum(len(q["ticks"]) for q in REF[pc])})
fo.close(); fr.close(); open(f"{OUT}/path_n.txt", "w").write("\n".join(map(str, ns)) + "\n")
M = {"조각": info, "F 모형 sha256": fsh, "θ": Fq["θ"], "path_raw sha256": fsha(f"{OUT}/path_raw.f32"), "ref_ticks sha256": fsha(f"{OUT}/ref_ticks.jsonl"),
     "원천": {k: list(v) for k, v in SRC.items()}, "prep_path sha256": fsha(__file__)}
json.dump(M, open(f"{OUT}/path_manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for q in info: print("PATH", q["i"], q["asr 채널"], q["act 채널"], q["원 확인 무음"], q["원 확인 tick"], flush=True)
print("PATHDONE", fsh[:12], flush=True)
