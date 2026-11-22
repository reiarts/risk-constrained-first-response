# -*- coding: utf-8 -*-
"""ref_path — P1 판단 경로 Python 기준기.
원 실행기 runner_hold_v0x.py 의 cont35 경로(ON_FIXED_SLOT=1)를 조각 JSON(prep_path) 입력으로 다시 쓴 것 + 동결 F · 시간 규칙 · 첫 응답.
모드:
  orig  : VAP = 원 S2 npz · 가용 = a_s(논리 공개) → 원 tick(ref_ticks.jsonl)과 확인 tick 집합 · 6열 · held 가 같아야 한다(기준기 자체 검사 · 다르면 멈춤).
  phone : VAP = 폰 출력(out<tag>_<i>.f32) · 가용 = 그 프레임을 낸 단계의 폰 완료 시각(trace<tag>.jsonl 의 done_ms) — 폰 통합 실행과 같은 입력으로 폰 기록을 대조.
출력: <out>.jsonl(tick 마다 {p, sil, e, t, j, X, held, s5, rv, fire}) · 화면 요약.
사용(phd-vap1-snap · /work · /pkg · /out · /fz · /o): python3 -I ref_path.py <fdtx_v4.py> orig|phone <out 접두> [tag]
"""
import json, sys, os, pickle, hashlib, collections
import numpy as np
FX, MODE, OUTP = sys.argv[1:4]; TAG = sys.argv[4] if len(sys.argv) > 4 else ""
sys.path.insert(0, "/pkg"); sys.path.insert(0, "/out/fx")
from turnjudge.features import TextState
from turnjudge.combiner import logit_s
from turnjudge.t8 import T8Scorer
from state import Commit, Observed, frames_from_runs
from hold_energy import frame_rms, hold_sig
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; L = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), L)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
scorer, make_der = L["scorer"], L["make_der"]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("REFSTOP", m, flush=True); sys.exit(3)
FZ = "/fz"; Fq = [q for q in json.load(open(f"{FZ}/policies.json", encoding="utf-8"))["정책"] if q["키"] == "F"][0]
Dm = pickle.load(open(f"{FZ}/models/{Fq['모형 pkl']}", "rb")); FSC = scorer(Dm["model"], Dm["cols"]); DER = make_der(Dm["rule"]); TH = Fq["θ"]
t8 = T8Scorer("/work/h2/t8prime_v2.pkl"); WAIT35 = 0.35
BUN = json.load(open("/o/bundle.json", encoding="utf-8"))["조각"]; NS = [int(x) for x in open("/o/path_n.txt").read().split()]
REF = collections.defaultdict(dict)
for l in open("/o/ref_ticks.jsonl", encoding="utf-8"):
    r = json.loads(l); REF[r["piece"]][r["sil"]] = r
VDIRS = ["/out/cal/vap_S2", "/out/h2fx/vap_S2"]
raw_all = np.fromfile("/o/path_raw.f32", "<f4"); offs = np.cumsum([0] + NS)
if MODE == "phone":
    TR = collections.defaultdict(list)
    for l in open(f"/o/phone/trace{TAG}.jsonl", encoding="utf-8"):
        q = json.loads(l)
        if q.get("k") == "step": TR[q["p"]].append(q)
def run_piece(i):
    pc = BUN[i]["piece"]; J = json.load(open(f"/o/path_{i}.json", encoding="utf-8"))
    cm = Commit(J["chunk_end"], J["chunk_frames"]); ob = Observed(frames_from_runs(J["act"], cm.n), cm, fixed=True); s0, s1 = ob.slots
    raw = raw_all[offs[i]:offs[i + 1]]; rms = frame_rms(raw, 16000)
    if MODE == "orig":
        z = None
        for d in VDIRS:
            if os.path.exists(f"{d}/{pc}.npz"): z = np.load(f"{d}/{pc}.npz")
        P = {0: z["p0"], 1: z["p1"]}; nf = len(P[0])
        v = (np.arange(nf) + 1) / 50.0; ii = np.ceil((v + 0.05) / 0.01 - 1e-9).astype(int) - 1
        kk = np.searchsorted(cm.cum, np.clip(ii, 0, cm.n - 1), side="right"); mready = cm.ce[np.clip(kk, 0, len(cm.ce) - 1)]; mready[ii >= cm.n] = cm.ce[-1]
        a_f = np.maximum(np.maximum(v, mready), ob.ready_t)
    else:
        nf = int(NS[i] / 16000 * 50) + 1; x = np.fromfile(f"/o/phone/out{TAG}_{i}.f32", "<f4"); assert len(x) == 2 * nf, (i, len(x), nf)
        P = {0: x[:nf], 1: x[nf:]}; st = sorted(TR[i], key=lambda q: q["g"])
        if [q["g"] for q in st] != list(range(len(st))): stop(f"단계 순서 {i}")
        done = np.array([q["done_ms"] for q in st]) / 1000.0; a_f = np.array([done[min(f // 5, len(done) - 1)] for f in range(nf)])
    TS = {}
    for c in (s0, s1):
        rec = J["asr"].get(str(c))
        if rec is None: TS[c] = None; continue
        ts = TextState(); tb = collections.defaultdict(list); dprev = 0.0
        for cum, k, s, pr in rec["tokens"]: tb[k].append((cum, s, pr))
        for k, e in enumerate(rec["chunks"]):
            d = max(e, cm.ready_time(e), dprev); dprev = d; ts.feed_chunk(e, d, tb.get(k, []))
        TS[c] = ts
    D = J["D"]; grid = [round(float(t), 2) for t in np.arange(0, D, 0.1) if t < D]
    out = []; k = 0; open_i = None; fired = {}
    for t in grid:
        if open_i is not None:
            e, ae, end, eo = ob.sil[open_i]
            if eo is not None and eo <= t + 1e-12: open_i = None
        while k < len(ob.sil) and ob.sil[k][1] <= t + 1e-12:
            e, ae, end, eo = ob.sil[k]; ki = k; k += 1
            if eo is not None and eo <= t + 1e-12: continue
            if ae < ob.ready_t - 1e-12: continue
            open_i = ki
        if open_i is None: continue
        e, ae, end, eo = ob.sil[open_i]
        if t < e + WAIT35 - 1e-9: continue
        X = None; j = -1
        if t >= ob.ready_t:
            fmax = min(nf - 1, int(t * 50)) - 1
            if fmax >= 0:
                j = int(np.searchsorted(a_f[:fmax + 1], t + 1e-12, side="right")) - 1
                cur = ob.cur(t); o = 0 if cur == s0 else 1
                if j >= 0 and not np.isnan(P[o][j]) and TS.get(cur) is not None:
                    s = round(float(P[o][j]), 4); txt, meta, mxd = TS[cur].query(t); X = [logit_s(s), t8.score(txt)] + meta
        hs = hold_sig(rms, cm.C(t), ob.sil, t, e)
        out.append({"p": i, "sil": open_i, "e": round(e, 3), "t": t, "j": j, "X": X, "held": bool(hs[0])})
    # 동결 F · 시간 규칙 · 첫 응답(OnRegion.count 와 같은 규칙: held → NaN · 파생 · NaN → −1 · 처음 ≥ θ)
    bys = collections.defaultdict(list)
    for q in out: bys[q["sil"]].append(q)
    for si, lst in bys.items():
        Xa = np.array([q["X"] if q["X"] is not None else [np.nan] * 6 for q in lst], float)
        S = {"X": Xa, "t": np.array([q["t"] for q in lst]), "e": lst[0]["e"], "held": np.array([q["held"] for q in lst])}
        s5 = FSC(S); v = np.where(S["held"], np.nan, s5); rv = DER(S["t"], S["e"], v); vv = np.nan_to_num(rv, nan=-1.0); hit = np.nonzero(vv >= TH)[0]
        for n_, q in enumerate(lst):
            q["s5"] = None if not np.isfinite(s5[n_]) else float(s5[n_]); q["rv"] = None if not np.isfinite(rv[n_]) else float(rv[n_]); q["fire"] = bool(len(hit) and n_ == hit[0])
    return pc, out, ob
tot = collections.Counter(); fo = open(f"{OUTP}.jsonl", "w", encoding="utf-8"); xmax = 0.0
PIECES = sorted(TR) if MODE == "phone" else list(range(len(BUN)))
for i in PIECES:
    pc, out, ob = run_piece(i); fo.write("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in out))
    tot["tick"] += len(out); tot["응답"] += sum(q["fire"] for q in out)
    R = REF[pc]; got = collections.defaultdict(list)
    for q in out: got[q["sil"]].append(q)
    if set(got) != set(R): tot["무음 집합 다름"] += 1
    for si, r in R.items():
        a = [round(x[0], 2) for x in r["ticks"]]; b = [q["t"] for q in got.get(si, [])]
        if a != b: tot["tick 집합 다름"] += 1; continue
        for x, q in zip(r["ticks"], got[si]):
            if bool(x[2]) != q["held"]: tot["held 다름"] += 1
            xo = x[6]
            if (xo is None) != (q["X"] is None): tot["X 유무 다름"] += 1; continue
            if xo is None: continue
            dcol = [abs(u - w) for u, w in zip(xo, q["X"])]
            if MODE == "orig" and max(dcol) > 0: tot["6열 다름"] += 1
            if max(dcol[1:]) > 0: tot["2~6열 다름"] += 1
            xmax = max(xmax, max(dcol[1:]))
fo.close()
print("REFSUM", MODE, TAG, json.dumps(dict(tot), ensure_ascii=False), "2~6열 최대차", xmax, "sha", fsha(__file__)[:12], flush=True)
if MODE == "orig" and any(tot[k] for k in ("무음 집합 다름", "tick 집합 다름", "held 다름", "X 유무 다름", "6열 다름")): stop("orig 모드가 원 tick 과 다름")
