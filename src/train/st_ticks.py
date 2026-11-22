# -*- coding: utf-8 -*-
"""st_ticks — Smart Turn v3 비교용 판단 시점 목록 · 점수 · 평가(71517 · 탐색 · 비교 대상 보강).
모드:
  list  (phd-vap1-snap · /out = online) : onprep 의 cont35 확인 tick 을 (src · piece · 무음 순번 · t · held) 로 내보냄 → /st/ticks.jsonl(/st = 호스트 출력 폴더)
  score <i> <n> (vllm 이미지 CPU · /m 모델 · /work vap1 · /st = 출력 폴더) : 조각 i::n 몫의 보류 아닌 tick 마다 Smart Turn 끝 확률
        공식 inference.py(39a6422b)와 같은 전처리 — 그 시각까지 마지막 8초(짧으면 앞 0) · WhisperFeatureExtractor(chunk_length=8 · do_normalize) → /st/score_<i>.jsonl
        입력 = 71517 섞인 모노(우리 앞단과 같은 녹음) · 보류 tick 은 계산하지 않고 NaN(우리 판단층과 같은 규칙) · 특징 결측은 따지지 않음(Smart Turn 은 ASR 특징이 필요 없음)
  eval  (phd-vap1-snap · /out = online) : 겹 k 마다 cal 에서 λ 격자별 θ(같은 sel) → outer 합침 U1.5 · 끼어듦 · 발화 중/h · 시작 지연 m ∈ {0.35, 0.7}(k=1) · 원래 임계 0.5 판 · 산출 /st/eval.json
판정 아님 · 재학습 없음(공개 가중치 그대로 · 점수만 같은 θ 절차로 보정)."""
import sys, os, json, glob, hashlib
import numpy as np
MODE = sys.argv[1]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def lib():
    FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
    try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
    except SystemExit as ex:
        if str(ex) != "모드?": raise
    sys.argv = _a; return F
if MODE == "list":
    F = lib(); P_ON, _, _ = F["load"](); POL = F["POL"]; n = 0
    with open("/st/ticks.jsonl", "w", encoding="utf-8") as fo:
        for P in P_ON:
            fo.write(json.dumps({"src": P["src"], "piece": P["piece"], "sil": [[j, [round(float(x), 3) for x in S["t"]], [bool(h) for h in S["held"]]] for j, S in enumerate(P["sil"][POL])]}, ensure_ascii=False) + "\n")
            n += sum(len(S["t"]) for S in P["sil"][POL])
    print("STLISTDONE 조각", len(P_ON), "tick", n, "onprep", F["ONP"][:16], flush=True)
elif MODE == "score":
    import time, soundfile as sf, onnxruntime as ort
    from transformers import WhisperFeatureExtractor
    I, N = int(sys.argv[2]), int(sys.argv[3])
    so = ort.SessionOptions(); so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; so.inter_op_num_threads = 1; so.intra_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession("/m/smart-turn-v3.2-cpu.onnx", sess_options=so); fe = WhisperFeatureExtractor(chunk_length=8); L8 = 8 * 16000
    rows = [json.loads(l) for l in open("/st/ticks.jsonl", encoding="utf-8")][I::N]; done = set()
    outp = f"/st/score_{I}.jsonl"
    if os.path.exists(outp):
        for l in open(outp, encoding="utf-8"): r = json.loads(l); done.add((r["src"], r["piece"]))
    fo = open(outp, "a", encoding="utf-8"); t0 = time.time(); k = 0
    for r in rows:
        if (r["src"], r["piece"]) in done: continue
        x, sr = sf.read(f"/work/train71517/wav/{r['piece']}.wav", dtype="float32", always_2d=True); assert sr == 16000; a = x.mean(1)
        out = []
        for j, T, H in r["sil"]:
            ps = []
            for t, h in zip(T, H):
                if h: ps.append(None); continue
                end = int(round(t * 16000)); seg = a[max(0, end - L8):end]; seg = np.pad(seg, (L8 - len(seg), 0)) if len(seg) < L8 else seg
                f = fe(seg, sampling_rate=16000, return_tensors="np", padding="max_length", max_length=L8, truncation=True, do_normalize=True).input_features.squeeze(0).astype(np.float32)[None]
                ps.append(round(float(sess.run(None, {"input_features": f})[0][0].item()), 5)); k += 1
            out.append([j, ps])
        fo.write(json.dumps({"src": r["src"], "piece": r["piece"], "p": out}) + "\n"); fo.flush()
    print("STSCOREDONE", I, N, "tick", k, "초", round(time.time() - t0), flush=True)
elif MODE == "eval":
    F = lib(); OnRegion, sel, A0, B0, G, POL = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"]
    P_ON, _, A = F["load"](); SC = {}
    for p in sorted(glob.glob("/st/score_*.jsonl")):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); key = (r["src"], r["piece"])
            if key in SC: raise SystemExit(f"STEVALSTOP 중복 {key}")
            SC[key] = {j: np.array([np.nan if v is None else v for v in ps], float) for j, ps in r["p"]}
    miss = [P["piece"] for P in P_ON if (P["src"], P["piece"]) not in SC]
    if miss: raise SystemExit(f"STEVALSTOP 점수 없는 조각 {len(miss)}")
    IDX = {}
    for P in P_ON:
        for j, S in enumerate(P["sil"][POL]):
            v = SC[(P["src"], P["piece"])][j]
            if len(v) != len(S["t"]): raise SystemExit(f"STEVALSTOP tick 수 불일치 {P['piece']} {j}")
            IDX[id(S)] = v
    f = lambda S: IDX[id(S)]
    out = {"script": fsha(os.path.abspath(__file__)), "fdtx": fsha("/out/fx/fdtx_v4.py"), "판": {}}
    for m in (0.35, 0.7):
        der = F["v0p_derived"](1, m, F["WAIT"][POL]); rec = {"λ": {}, "0.5 임계": None}; tot = {str(l): {} for l in G}; tot05 = {}
        for K in range(5):
            role = A["역할"][str(K)]; cal = [P for P in P_ON if role[P["comp"]] == "cal"]; outer = [P for P in P_ON if role[P["comp"]] == "outer"]
            AG = OnRegion(cal, POL, f, der).aggs(); RO = OnRegion(outer, POL, f, der)
            for l in G:
                b, _ = sel(AG, l * A0, l * B0); F["addc"](tot[str(l)], RO.count(b["θ"] if b else None))
            F["addc"](tot05, RO.count(0.5))
        def met(c): return {"U1.5": c["sa1.5"] / c["s"], "끼어듦": c["hi"] / c["h"], "발화 중/h": c["speech"] / (c["min"] / 60), "외부 α 안": c["hi"] / c["h"] <= A0, "외부 β 안": c["speech"] / (c["min"] / 60) <= B0}
        rec["λ"] = {l: met(c) for l, c in tot.items()}; rec["0.5 임계"] = met(tot05); out["판"][f"m={m}"] = rec
        print("STEVAL m", m, "λ0.7", {k_: round(v, 4) if isinstance(v, float) else v for k_, v in rec["λ"]["0.7"].items()}, "0.5", {k_: round(v, 4) if isinstance(v, float) else v for k_, v in rec["0.5 임계"].items()}, flush=True)
    json.dump(out, open("/st/eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("STEVALDONE", flush=True)
