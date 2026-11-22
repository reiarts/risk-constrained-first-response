# -*- coding: utf-8 -*-
"""st_user — Smart Turn v3.2 **사용자 턴 입력 판**(71517 · 탐색 · 공식 사용법 "사용자 현재 턴 오디오" 에 가까운 인과적 입력).
모드:
  score <i> <n> (vllm 이미지 CPU · /m 모델 · /work vap1 · /out online(읽기) · /st 출력)
     판단 시점 t 마다: 실행기와 같은 화자 분리 관측(state.Observed · fixed slot · cal = /out/cal/ds.jsonl · holdout2 = /out/h2run/ds.jsonl)에서
     지금 말차례 화자 u = ob.cur(t)(t 까지 알려진 발화 끝만 씀) · 상대 o. 마지막 8초 창 안에서 **t 까지 확정된 프레임(Commit.C(t) 이전) 가운데
     o 만 활동이고 u 는 활동 아닌 10ms 프레임을 0 으로** 지운다(확정 안 된 프레임 · 겹친 발화 · 무음은 그대로) → 공식 inference.py 전처리 그대로 → /st/user/score_<i>.jsonl
     보류 tick 은 계산하지 않음(None) · 입력 = 71517 섞인 모노(우리 앞단과 같은 녹음).
  eval (phd-vap1-snap · /out online · /st) : bl_eval 과 같은 평가(같은 OnRegion · sel · 지연 m ∈ {0.35, 0.7} · λ 격자 · 자기 λ* · 성분 계수) + QA(무늬 · 범위 · 개수 · 해시)
산출 /st/user/eval.json · /st/user/per.jsonl"""
import sys, os, json, glob, hashlib, collections
import numpy as np
MODE = sys.argv[1]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
if MODE == "score":
    import time, soundfile as sf, onnxruntime as ort
    from transformers import WhisperFeatureExtractor
    sys.path.insert(0, "/out/fx"); from state import Commit, Observed, frames_from_runs
    I, N = int(sys.argv[2]), int(sys.argv[3]); os.makedirs("/st/user", exist_ok=True)
    so = ort.SessionOptions(); so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL; so.inter_op_num_threads = 1; so.intra_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession("/m/smart-turn-v3.2-cpu.onnx", sess_options=so); fe = WhisperFeatureExtractor(chunk_length=8); L8 = 8 * 16000; SPF = 160  # 10ms = 160 표본
    DS = {}
    for src, p in (("cal", "/out/cal/ds.jsonl"), ("holdout2", "/out/h2run/ds.jsonl")):
        for l in open(p, encoding="utf-8"): r = json.loads(l); DS[(src, r["piece"])] = r
    rows = [json.loads(l) for l in open("/st/ticks.jsonl", encoding="utf-8")][I::N]; outp = f"/st/user/score_{I}.jsonl"; done = set()
    if os.path.exists(outp):
        for l in open(outp, encoding="utf-8"): r = json.loads(l); done.add((r["src"], r["piece"]))
    fo = open(outp, "a", encoding="utf-8"); t0 = time.time(); k = 0; st = collections.Counter()
    for r in rows:
        key = (r["src"], r["piece"])
        if key in done: continue
        d = DS[key]; cm = Commit(d["chunk_end"], d["chunk_frames"]); ob = Observed(frames_from_runs(d["act"], cm.n), cm, fixed=True)
        x, sr = sf.read(f"/work/train71517/wav/{r['piece']}.wav", dtype="float32", always_2d=True); assert sr == 16000; a = x.mean(1)
        out = []
        for j, T, H in r["sil"]:
            ps = []
            for t, h in zip(T, H):
                if h: ps.append(None); continue
                end = int(round(t * 16000)); beg = max(0, end - L8); seg = a[beg:end].copy()
                u = ob.cur(t); o = [c for c in ob.slots if c != u]; nC = int(round(cm.C(t) / 0.01))  # t 까지 확정된 프레임 수
                if u is not None and o:
                    au = ob.act[u]; ao = ob.act[o[0]]; f0 = beg // SPF; f1 = min((end + SPF - 1) // SPF, nC, len(au))
                    if f1 > f0:
                        m = ao[f0:f1] & ~au[f0:f1]
                        for fi in np.flatnonzero(m):
                            s0 = (f0 + fi) * SPF - beg; seg[max(0, s0):max(0, s0 + SPF)] = 0.0
                        st["지운 프레임"] += int(m.sum()); st["창 프레임"] += f1 - f0
                else: st["화자 불명 tick"] += 1
                seg = np.pad(seg, (L8 - len(seg), 0)) if len(seg) < L8 else seg
                f = fe(seg, sampling_rate=16000, return_tensors="np", padding="max_length", max_length=L8, truncation=True, do_normalize=True).input_features.squeeze(0).astype(np.float32)[None]
                ps.append(round(float(sess.run(None, {"input_features": f})[0][0].item()), 5)); k += 1
            out.append([j, ps])
        fo.write(json.dumps({"src": r["src"], "piece": r["piece"], "p": out}) + "\n"); fo.flush()
    print("STUSERDONE", I, N, "tick", k, dict(st), "초", round(time.time() - t0), flush=True)
elif MODE == "eval":
    FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
    try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
    except SystemExit as ex:
        if str(ex) != "모드?": raise
    sys.argv = _a
    OnRegion, sel, A0, B0, G, POL, addc, ext_fail = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"], F["addc"], F["ext_fail"]; WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
    P_ON, _, A = F["load"]()
    TL = {}; nexp = 0
    for l in open("/st/ticks.jsonl", encoding="utf-8"):
        r = json.loads(l); TL[(r["src"], r["piece"])] = {j: H for j, _, H in r["sil"]}; nexp += sum(1 for j, _, H in r["sil"] for h in H if not h)
    SC = {}; nfin = 0; bad = 0; n05 = 0
    for p in sorted(glob.glob("/st/user/score_*.jsonl")):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); key = (r["src"], r["piece"])
            if key in SC: raise SystemExit(f"STUSTOP 조각 중복 {key}")
            js = [j for j, _ in r["p"]]
            if len(js) != len(set(js)) or set(js) != set(TL[key]): raise SystemExit(f"STUSTOP 무음 목록 {key}")
            dd = {}
            for j, ps in r["p"]:
                H = TL[key][j]
                if len(ps) != len(H) or any((v is None) != h for v, h in zip(ps, H)): raise SystemExit(f"STUSTOP held 무늬 {key} {j}")
                for v in ps:
                    if v is None: continue
                    nfin += 1; n05 += (v == 0.5); bad += not (np.isfinite(v) and 0 <= v <= 1)
                dd[j] = np.array([np.nan if v is None else v for v in ps], float)
            SC[key] = dd
    if set(SC) != set(TL) or bad or nfin != nexp: raise SystemExit(f"STUSTOP 점수 이상 조각 {len(SC)}/{len(TL)} bad {bad} 수 {nfin}/{nexp}")
    IDX = {}
    for P in P_ON:
        for j, S in enumerate(P["sil"][POL]):
            v = SC[(P["src"], P["piece"])][j]
            if len(v) != len(S["t"]) or not np.array_equal(np.isnan(v), S["held"]): raise SystemExit("STUSTOP onprep 무늬")
            IDX[id(S)] = v
    f = lambda S: IDX[id(S)]
    OUT = {"script": fsha(os.path.abspath(__file__)), "fdtx": fsha(FX), "QA": {"비보류 점수": nfin, "0.50000": n05, "모델 sha": fsha("/m/smart-turn-v3.2-cpu.onnx"), "ticks sha": fsha("/st/ticks.jsonl")}, "군": {}}; PER = []
    for m in (0.35, 0.7):
        der = v0p(1, m, WAIT); R = {"PER": {str(l): {} for l in G}, "self_v": {str(l): [] for l in G}}
        for K in range(5):
            role = A["역할"][str(K)]; cal = [P for P in P_ON if role[P["comp"]] == "cal"]; byc = collections.defaultdict(list)
            for P in P_ON:
                if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
            asg = F["split_cal"](P_ON, role); half = {h: [P for P in cal if asg[P["comp"]] == h] for h in "AB"}
            AG = OnRegion(cal, POL, f, der).aggs(); AGh = {h: OnRegion(half[h], POL, f, der).aggs() for h in "AB"}; RO = {c: OnRegion(Ps, POL, f, der) for c, Ps in byc.items()}; RH = {h: OnRegion(half[h], POL, f, der) for h in "AB"}
            for lam in G:
                b, _ = sel(AG, lam * A0, lam * B0); th = b["θ"] if b else None
                for c_, Rg in RO.items():
                    cc = Rg.count(th); R["PER"][str(lam)][c_] = cc; PER.append({"군": f"STU m={m}", "λ": str(lam), "겹": K, "성분": c_, **{k_: cc[k_] for k_ in ("s", "sa1.5", "h", "hi", "speech", "min", "fires")}})
                for s_, d_ in (("A", "B"), ("B", "A")):
                    bb, _ = sel(AGh[s_], lam * A0, lam * B0); R["self_v"][str(lam)].append(ext_fail(RH[d_].count(bb["θ"] if bb else None)))
        pooled = {}
        for lam in G:
            tot = {}
            for cc in R["PER"][str(lam)].values(): addc(tot, cc)
            pooled[str(lam)] = {"U1.5": tot["sa1.5"] / tot["s"], "끼어듦": tot["hi"] / tot["h"], "발화 중/h": tot["speech"] / (tot["min"] / 60), "두 상한": not ext_fail(tot), "자기 v": float(np.mean(R["self_v"][str(lam)]))}
        ok = [l for l in G if np.mean(R["self_v"][str(l)]) <= 0.10 + 1e-12]; ls = max(ok) if ok else None
        OUT["군"][f"STU m={m}"] = {"pooled": pooled, "자기 λ*": ls, "λ* 의 U": pooled[str(ls)]["U1.5"] if ls is not None else None}
        print("STUEVAL m", m, {l: round(pooled[l]["U1.5"], 4) for l in ("1.0", "0.7", "0.4")}, "λ*", ls, flush=True)
    json.dump(OUT, open("/st/user/eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    with open("/st/user/per.jsonl", "w", encoding="utf-8") as fo:
        for r in PER: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("STUEVALDONE", flush=True)
else: raise SystemExit("모드?")
