# -*- coding: utf-8 -*-
"""online.runner_hold_v0x — 온라인 tick 실행기 · 특징 sidecar 판: 확인 tick 칸 끝에 head 입력 6칸(x)을 덧붙인다(원 칸 0~5 는 그대로).
  V0(적응 VAP 확률 = sigmoid(logit_s)) 군을 쓸 수 있다.
  격자 처리 · 특징 · head 적용은 온라인 실행기와 같고, 재개 의심 에너지 보류 신호를 함께 기록한다.
  θ 대신 **확인 tick 기록**을 낸다: 무음마다 정책이 실제로 점수를 비교하는 tick(cont: t ≥ e + 대기 · event: 목표가 소비되는 tick)의 (t · p · 보류 신호).
  채점기가 같은 기록으로 θ 선택(무보류)과 보류 유무 응답을 만든다: 응답 = 처음으로 p ≥ θ 이고(보류 조건이면) 보류 신호가 꺼진 확인 tick. Policy 의미와 같다(cont 는 보류 뒤 다음 격자 · event 는 보류된 목표 소비).
  보류 신호: r_j = max(RMS, 1e-6) · L_recent = 20log10(mean r_j over 완전 프레임 ⊂ [t−0.15, t)) · L_base = median(20log10 r_j over 완전 프레임 ⊂ 현재 무음 [e, C(t)−0.05) · 10개 이상)
  · 부족하면 t 까지 commit 된 관측상 무음 프레임 누적 · 없으면 보류 안 함(baseline_missing) · 보류 = L_recent − L_base > 10(엄격) · 비유한이면 중단. 확인 tick 칸: [t, {군: p}, held, [L_recent, L_base, 출처, n_base, C(t)], a_s, txt_done].
  head: ON_HEADS="<fold0 head pkl>,<fold1 head pkl>" + ON_FOLDS(<folds json>) + ON_PAIR(<piece→pair json>) 이면 조각의 fold 를 뺀 head(OOF) · 없으면 gen_v2.
사용(phd-vap1-snap · CPU): python3 runner_hold_v0x.py /work /pkg S2 <ds jsonl> <vap 폴더> <asr jsonl> <조각 목록 json> <출력 tick jsonl>   (환경: ON_WAV · ON_HEADS · ON_FOLDS · ON_PAIR · ON_ARMS)
"""
import json, os, sys, time, hashlib, collections, pickle
import numpy as np, soundfile as sf
W, PKG, COND, DS, VD, ASR, LIST, OUT = sys.argv[1:9]
sys.path.insert(0, PKG); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{W}/h2")
from turnjudge.features import TextState  # noqa: E402
from turnjudge.policy import WAIT, EVENT_TARGETS  # noqa: E402
from turnjudge.combiner import logit_s  # noqa: E402
from turnjudge.t8 import T8Scorer  # noqa: E402
FIXED = os.environ.get("ON_FIXED_SLOT") == "1"  # 고정 slot 대조 · 기본 꺼짐
from state import Commit, Observed, frames_from_runs  # noqa: E402
from hold_energy import frame_rms, hold_sig as _hold_sig, RW, DB  # noqa: E402  (보류 신호 수식 · 경계 selftest 는 hold_energy.py)
_a = sys.argv; sys.argv = [sys.argv[0], "none"]
import h2_gen as G  # noqa: E402
sys.argv = _a
assert COND == "S2"
ARMS = tuple(os.environ.get("ON_ARMS", "F6p,G1").split(",")); POLS = ("cont35", "event", "cont10"); WAVR = os.environ.get("ON_WAV", f"{W}/train71517/wav")
t8 = T8Scorer(f"{W}/h2/t8prime_v2.pkl")
if os.environ.get("ON_HEADS"):
    HP = os.environ["ON_HEADS"].split(","); FOLDS = [set(f) for f in json.load(open(os.environ["ON_FOLDS"]))["fold"]]; PAIR = json.load(open(os.environ["ON_PAIR"]))
    HEADS = [{a: G.Head(a, pickle.load(open(p, "rb"))[a]) for a in ARMS} for p in HP]
    def FOLD_OF(pc): return [k for k, f in enumerate(FOLDS) if PAIR[pc] in f][0]
    def heads_for(pc): return HEADS[FOLD_OF(pc)]
    HSRC = {"OOF": [hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] for p in HP]}
else:
    gh = pickle.load(open(f"{W}/h2/gen_v2.pkl", "rb")); H0 = {a: G.Head(a, gh[a]) for a in ARMS if a != "V0"}  # V0 = VAP 확률 그대로(학습 없음)
    def heads_for(pc): return H0
    def FOLD_OF(pc): return None
    HSRC = {"gen_v2": hashlib.sha256(open(f"{W}/h2/gen_v2.pkl", "rb").read()).hexdigest()[:16]}
DSR = {json.loads(l)["piece"]: json.loads(l) for l in open(DS, encoding="utf-8")}
AS = collections.defaultdict(dict)
for l in open(ASR, encoding="utf-8"):
    c = json.loads(l); AS[c["piece"]][int(c["spk"])] = c
FR = 0.01
pieces = json.load(open(LIST, encoding="utf-8")); fo = open(OUT, "w", encoding="utf-8"); stat = collections.Counter(); t0 = time.time()
for pc in sorted(pieces):
    r = DSR[pc]; cm = Commit(r["chunk_end"], r["chunk_frames"]); D = r["D"]
    ob = Observed(frames_from_runs(r["act"], cm.n), cm, fixed=FIXED); z = np.load(f"{VD}/{pc}.npz"); stat["조각"] += 1
    if len(ob.slots) < 2: stat["slot 미형성 조각"] += 1; continue
    x, sr = sf.read(f"{WAVR}/{pc}.wav", dtype="float32"); x = x[:, 0] if x.ndim > 1 else x; rms = frame_rms(x, sr)
    s0, s1 = ob.slots; P = {0: z["p0"], 1: z["p1"]}; nf = len(P[0])
    v = (np.arange(nf) + 1) / 50.0; ii = np.ceil((v + 0.05) / 0.01 - 1e-9).astype(int) - 1
    kk = np.searchsorted(cm.cum, np.clip(ii, 0, cm.n - 1), side="right"); mready = cm.ce[np.clip(kk, 0, len(cm.ce) - 1)]; mready[ii >= cm.n] = cm.ce[-1]
    a_s = np.maximum(np.maximum(v, mready), ob.ready_t)
    TS = {}
    for c in (s0, s1):
        rec = AS[pc].get(c)
        if rec is None: stat["기술 실패: ASR 채널 없음"] += 1; TS[c] = None; continue
        st = TextState(); tb = collections.defaultdict(list); dprev = 0.0
        for tk in rec["tokens"]: tb[int(tk[1])].append((tk[0], tk[4], tk[5]))
        for k, ck in enumerate(rec["chunks"]):
            e = float(ck[0]); d = max(e, cm.ready_time(e), dprev); dprev = d; st.feed_chunk(e, d, tb.get(k, []))
        TS[c] = st
    grid = [round(float(t), 2) for t in np.arange(0, D, 0.1) if t < D]
    F = []
    for t in grid:
        if t < ob.ready_t: F.append(None); continue
        fmax = min(nf - 1, int(t * 50)) - 1
        if fmax < 0: F.append(None); continue
        j = int(np.searchsorted(a_s[:fmax + 1], t + 1e-12, side="right")) - 1
        cur = ob.cur(t); o = 0 if cur == s0 else 1
        if j < 0 or np.isnan(P[o][j]) or TS.get(cur) is None: F.append(None); continue
        s = round(float(P[o][j]), 4); txt, meta, mxd = TS[cur].query(t)
        F.append((j, float(a_s[j]), mxd, [logit_s(s), t8.score(txt)] + meta))
    idx = [i for i, f in enumerate(F) if f is not None]; X = np.array([F[i][3] for i in idx], dtype=float); HD = heads_for(pc)
    PR = {a: np.full(len(grid), np.nan) for a in ARMS}
    if len(idx):
        for a in ARMS: PR[a][idx] = np.round(1.0 / (1.0 + np.exp(-X[:, 0])), 5) if a == "V0" else np.round(HD[a].p(X), 5)
    # 보류 신호(정책과 무관 · 격자마다 · t 뒤 음성 안 씀)
    def hold_sig(t, e):
        try: return _hold_sig(rms, cm.C(t), ob.sil, t, e)
        except ValueError as ex: raise SystemExit(f"{ex} {pc} {t}")
    for pol in POLS:
        k = 0; open_i = None; tg = []; recs = collections.defaultdict(list)
        for gi, t in enumerate(grid):
            if open_i is not None:
                e, ae, end, eo = ob.sil[open_i]
                if eo is not None and eo <= t + 1e-12: open_i = None
            while k < len(ob.sil) and ob.sil[k][1] <= t + 1e-12:
                e, ae, end, eo = ob.sil[k]; ki = k; k += 1
                if eo is not None and eo <= t + 1e-12: continue
                if ae < ob.ready_t - 1e-12:
                    if pol == POLS[0]: stat["미준비 중 시작된 무음(후보 제외)"] += 1
                    continue
                open_i = ki; tg = [e + x_ for x_ in EVENT_TARGETS] if pol == "event" else []
            if open_i is None: continue
            e, ae, end, eo = ob.sil[open_i]
            if pol == "event":
                hit = False
                while tg and t >= tg[0] - 1e-9: tg.pop(0); hit = True
                if not hit: continue
            elif t < e + WAIT[pol] - 1e-9: continue
            hs = hold_sig(t, e); f = F[gi]
            recs[open_i].append([t, {a: (None if np.isnan(PR[a][gi]) else float(PR[a][gi])) for a in ARMS}, hs[0], list(hs[1:]),
                                 (round(f[1], 4) if f else None), (round(float(f[2]), 4) if f else None),
                                 (None if f is None else [float(v_) for v_ in f[3]])])  # sidecar: 특징 6칸(head 입력 그대로 · 원 칸 0~5 불변)
            if hs[3] == "없음": stat[f"baseline_missing {pol}"] += 1
        for si, lst in recs.items():
            e, ae, end, eo = ob.sil[si]
            fo.write(json.dumps({"piece": pc, "fold": FOLD_OF(pc), "pol": pol, "sil": si, "e": round(e, 3), "ae": round(ae, 4), "end": end, "end_obs": eo, "ticks": lst}, ensure_ascii=False) + "\n")
            stat[f"확인 무음 {pol}"] += 1; stat[f"확인 tick {pol}"] += len(lst); stat[f"보류 신호 tick {pol}"] += sum(1 for q in lst if q[2])
    if stat["조각"] % 50 == 0: print(stat["조각"], "/", len(pieces), f"{time.time() - t0:.0f}s", flush=True)
fo.close()
log = {"조건": COND, "군": ARMS, "head": HSRC, **dict(stat), "보류 상수": {"창": RW, "dB": DB, "마스크 여유": 0.05, "기준 최소 프레임": 10}, "hold_energy sha256": hashlib.sha256(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hold_energy.py"), "rb").read()).hexdigest(), "script sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(), "초": round(time.time() - t0, 1)}
json.dump(log, open(OUT + ".log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("RUNNERHOLDDONE", json.dumps(log, ensure_ascii=False), flush=True)
