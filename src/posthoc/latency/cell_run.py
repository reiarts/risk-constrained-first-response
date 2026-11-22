"""모의 지연(보강 계획 v0.4a) — 지연 재생 · tick 재구성 · 겹별 재학습(실시간 fit tick) · 겹 안 λ · outer 채점. 한 실행 = 한 조건(앞단 × 지연).
조건 이름:
  orig            : 원 연구 VAP 스트림(즉시 · 기존 tick 그대로) → R★(F · G) · T8 보조 · B
  E0:trace        : 20초 창 · 2초 격자 · 처리 시간 = ③a trace(rt_trace_2s.jsonl) 의 done − start 를 기록 순서대로(조각마다 seed 로 정한 시작점 · 끝에서 처음으로)
  E0:fix1.4       : 20초 창 · 처리 시간 고정 1.4초(통제 보조)
  E1:fix0.5 · E1:fix0.75 · E1:fix1.0 : 8초 창 · 1초 격자 · 처리 시간 고정
스케줄(③a 규칙): 점수 있는 cutoff 마다 시작 = max(c, 앞 작업 완료) · 시작 ≥ 다음 격자 시각이면 건너뜀 · 아니면 완료 = 시작 + 처리 시간에 공개.
tick 재구성: 원래 VAP 특징이 유한했던 tick 만 대상(원래 미가용 tick 은 그대로 NaN) · 채널 순서 o(t) = cur(t)(rt_score 와 같음) ·
  값 = 공개 시각 ≤ t 이고 같은 o 인 가장 최근 점수 → logit_s(round(v, 4)) · 나이 = t − (그 점수 프레임 j 의 끝 (j+1)·0.02) · [0, 10] · 없으면 NaN.
  즉시판(P0 학습용) = 공개 시각을 cutoff 로 둔 같은 재구성.
정책: P0 = 즉시판 tick 으로 학습(6열) · P1 = 지연판 tick 으로 학습(6열 + 나이) · 둘 다 θ/λ 는 지연판 cal 에서.
학습 행 = 실시간 fit tick 의 pol_rows 계약(보류 · 비유한 제외 · 사건당 가중 1 · 발화 중은 무음마다 가중 1) · cfg = base:F8 / base:GBDT 겹별 선택값 · 시간 규칙 [1, 0.7].
λ_k = 그 겹 cal 두 반쪽 교차(A→B · B→A)가 모두 예산을 지키는 가장 큰 λ(없으면 0.4) · θ_k = 그 겹 cal 전체에서 λ_k 예산 sel.
사용(phd-vap1-snap · CPU): python3 cell_run.py <fdtx_v4.py> <조건> <scores_E0.pkl> <scores_E1.pkl> <rt_trace_2s.jsonl> <T8_lr.pkl> <out.pkl>
"""
import json, sys, pickle, collections, time, copy
import numpy as np
FX, COND, SE0, SE1, TRACE, T8P, OUT = sys.argv[1:8]
sys.path.insert(0, "/pkg"); sys.path.insert(0, "/out/fx")
from turnjudge.combiner import logit_s
from state import Commit, Observed, frames_from_runs
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; L = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), L)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
load, fit_one, scorer, cached, make_der, OnRegion, sel, split_cal, ext_fail = (L[k] for k in ("load", "fit_one", "scorer", "cached", "make_der", "OnRegion", "sel", "split_cal", "ext_fail"))
A0, B0, G, POL, cfg_from, v0p, WAIT, addc = L["A0"], L["B0"], L["G"], L["POL"], L["cfg_from"], L["v0p_derived"], L["WAIT"][L["POL"]], L["addc"]
t0 = time.time(); P_ON, P_OFF, A = load(); RULE = [1, 0.7]; SEED = 20261117
DS = {}
for run in ("cal", "h2run"):
    for l in open(f"/out/{run}/ds.jsonl", encoding="utf-8"):
        r = json.loads(l); DS[r["piece"]] = r
def proc_gen(kind, n_pieces):
    if kind.startswith("fix"):
        v = float(kind[3:]); return lambda pi: (lambda: v)
    T = [q["done"] - q["start"] for q in (json.loads(l) for l in open(TRACE, encoding="utf-8")) if "p" in q and "done" in q]
    st = np.random.default_rng(SEED).integers(0, len(T), n_pieces)
    def per_piece(pi):
        i = [int(st[pi])]
        def nxt():
            v = T[i[0] % len(T)]; i[0] += 1; return v
        return nxt
    return per_piece
def publish(cuts, grid, nxt):
    """cuts (n, 5) = [c, o, j, k, val] → 공개 목록 [(공개, o, val, 프레임 끝)] · 건너뜀 수."""
    out = []; prev = -1e9; skip = 0
    for c, o, j, k, v in cuts:
        if o < 0 or not np.isfinite(v): continue
        avail = max(c, prev)
        if nxt is None: out.append((c, int(o), float(v), (j + 1) * 0.02)); continue
        if avail >= c + grid - 1e-9: skip += 1; continue
        prev = avail + nxt(); out.append((prev, int(o), float(v), (j + 1) * 0.02))
    return out, skip
def rebuild(P, pubs, ob):
    """P 의 cont35 무음 tick X 를 새 점수로 바꾼 사본(7열: 6특징 + 나이)."""
    s0 = ob.slots[0]; Q = dict(P); Q["sil"] = dict(P["sil"]); lst = []
    pubs = sorted(pubs); D = np.array([q[0] for q in pubs]) if pubs else np.zeros(0)
    for S in P["sil"][POL]:
        S2 = dict(S); X = np.full((len(S["t"]), 7), np.nan); X[:, :6] = S["X"]
        for i, t in enumerate(S["t"]):
            if not np.isfinite(S["X"][i][0]): continue
            o = 0 if ob.cur(float(t)) == s0 else 1; n = int(np.searchsorted(D, t + 1e-12, side="right")); hit = None
            for q in range(n - 1, -1, -1):
                if pubs[q][1] == o: hit = pubs[q]; break
            if hit is None: X[i, 0] = np.nan; continue
            X[i, 0] = logit_s(round(hit[2], 4)); X[i, 6] = min(max(t - hit[3], 0.0), 10.0)
        S2["X"] = X; lst.append(S2)
    Q["sil"][POL] = lst; return Q
def orig7(P):
    Q = dict(P); Q["sil"] = dict(P["sil"]); lst = []
    for S in P["sil"][POL]:
        S2 = dict(S); X = np.full((len(S["t"]), 7), np.nan); X[:, :6] = S["X"]; X[:, 6] = 0.0; X[~np.isfinite(S["X"][:, 0]), 6] = np.nan; S2["X"] = X; lst.append(S2)
    Q["sil"][POL] = lst; return Q
def rows(pieces, cols):
    Xs, ys, ws = [], [], []
    for P in pieces:
        ev = collections.defaultdict(list); spr = collections.defaultdict(list)
        for si, S in enumerate(P["sil"][POL]):
            for q in range(len(S["t"])):
                x = S["X"][q][cols]
                if S["held"][q] or not np.isfinite(x).all(): continue
                if S["sp"][q]: spr[si].append(x); continue
                k = int(S["ri"][q])
                if k < 0: continue
                t0_, g, lab = P["refs"][k]
                if lab == "shift":
                    if S["t"][q] - t0_ < 1.5: ev[k].append((x, 1))
                else: ev[k].append((x, 0))
        for lst in ev.values():
            for x, y in lst: Xs.append(x); ys.append(y); ws.append(1.0 / len(lst))
        for lst in spr.values():
            for x in lst: Xs.append(x); ys.append(0); ws.append(1.0 / len(lst))
    return np.array(Xs, float), np.array(ys, int), np.array(ws, float)
def evaluate(f, der, ev_pieces, role):
    calOn = [P for P in ev_pieces if role[P["comp"]] == "cal"]; byc = collections.defaultdict(list)
    for P in ev_pieces:
        if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
    asg = split_cal(ev_pieces, role); half = {h: [P for P in calOn if asg[P["comp"]] == h] for h in "AB"}
    AGh = {h: OnRegion(half[h], POL, f, der).aggs() for h in "AB"}; RH = {h: OnRegion(half[h], POL, f, der) for h in "AB"}
    ok = []
    for lam in G:
        good = True
        for s_, d_ in (("A", "B"), ("B", "A")):
            b, _ = sel(AGh[s_], lam * A0, lam * B0)
            if ext_fail(RH[d_].count(b["θ"] if b else None)): good = False
        if good: ok.append(lam)
    lam = max(ok) if ok else 0.4
    b, _ = sel(OnRegion(calOn, POL, f, der).aggs(), lam * A0, lam * B0); th = b["θ"] if b else None
    per = {c_: OnRegion(Ps, POL, f, der).count(th) for c_, Ps in byc.items()}
    return lam, th, per
def fV0(S):
    X = S["X"][:, :6]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
# ── 조건별 평가 판 · 학습 판 ──
info = {"조건": COND, "조각": len(P_ON)}
if COND == "orig":
    EV = [orig7(P) for P in P_ON]; TR0 = EV; TR1 = None
else:
    fe, dk = COND.split(":"); SC = pickle.load(open(SE0 if fe == "E0" else SE1, "rb")); grid = SC["격자"]; gen = proc_gen(dk, len(P_ON))
    EV, TR0 = [], []; skips = 0; npub = 0; miss = 0
    for pi, P in enumerate(P_ON):
        z = SC["조각"].get((P["src"], P["piece"]))
        if z is None or z["slots"] is None: miss += 1; EV.append(rebuild(P, [], type("O", (), {"slots": [0, 1], "cur": staticmethod(lambda t: 0)})())); TR0.append(EV[-1]); continue
        r = DS[P["piece"]]; cm = Commit(r["chunk_end"], r["chunk_frames"]); ob = Observed(frames_from_runs(r["act"], cm.n), cm, fixed=z["fixed"])
        assert list(ob.slots) == z["slots"], ("slot", P["piece"])
        pd, sk = publish(z["cuts"], grid, gen(pi)); pi_, _ = publish(z["cuts"], grid, None); skips += sk; npub += len(pd)
        EV.append(rebuild(P, pd, ob)); TR0.append(rebuild(P, pi_, ob))
    TR1 = EV; info.update({"격자": grid, "공개": npub, "건너뜀": skips, "점수 없는 조각": miss})
for Q, P in zip(EV, P_ON): Q["comp"] = P["comp"]
for Q, P in zip(TR0, P_ON): Q["comp"] = P["comp"]
# tick 가용성 집계
nt = na = 0; ages = []
for P in EV:
    for S in P["sil"][POL]:
        m0 = np.isfinite(S["X"][:, 1]); nt += int(m0.sum()); f0 = np.isfinite(S["X"][:, 0]) & m0; na += int(f0.sum()); ages.extend(S["X"][f0, 6].tolist())
info["tick"] = {"대상(글 특징 유한)": nt, "VAP 가용": na, "나이 p50": float(np.median(ages)) if ages else None, "나이 p90": float(np.percentile(ages, 90)) if ages else None}
print("CELLINFO", json.dumps(info, ensure_ascii=False), flush=True)
der = make_der(RULE); RES = {"info": info, "판": {}}
import os
if os.environ.get("FROZEN"):                                                    # 결과 뒤 참고(공개): 원 동결 정책(모형 · θ 고정)을 이 조건 tick 에 그대로 · 재선택 없음 · 개발 전체 조각
    FZ = os.environ["FROZEN"]; POLI = {q["키"]: q for q in json.load(open(f"{FZ}/policies.json", encoding="utf-8"))["정책"]}
    out = {}
    for key in ("F", "G", "B"):
        q = POLI[key]
        if q["점수"] == "v0": f = cached(fV0); d_ = v0p(1, 0.7, WAIT)
        else:
            Dm = pickle.load(open(f"{FZ}/models/{q['모형 pkl']}", "rb")); f = cached(scorer(Dm["model"], Dm["cols"])); d_ = make_der(Dm["rule"])
        c = OnRegion(EV, POL, f, d_).count(q["θ"]); out[key] = {"U1.5": c["sa1.5"] / c["s"], "R1": c["hi"] / c["h"], "R2/h": c["speech"] / (c["min"] / 60), "응답": c["fires"], "θ": q["θ"]}
        print("FROZEN", COND, key, round(out[key]["U1.5"] * 100, 2), round(out[key]["R1"] * 100, 3), round(out[key]["R2/h"], 2), out[key]["응답"], flush=True)
    pickle.dump({"info": info, "동결": out}, open(OUT, "wb")); sys.exit(0)
ARMS = []
for kind, base in (("fdt", "base:F8"), ("gbdt", "base:GBDT")):
    nm = "F" if kind == "fdt" else "G"
    if COND == "orig": ARMS.append((f"R★:{nm}", kind, base, TR0, list(range(6))))
    else:
        ARMS.append((f"P0:{nm}", kind, base, TR0, list(range(6))))
        ARMS.append((f"P1:{nm}", kind, base, TR1, list(range(7))))
for name, kind, base, TRS, cols in ARMS:
    tk = time.time(); R = {"겹": {}, "per": {}}
    for k in range(5):
        role = A["역할"][str(k)]; X, y, w = rows([P for P in TRS if role[P["comp"]] == "fit"], cols)
        p = cfg_from(base, k)["겹"][str(k)]["cfg"]; M = fit_one(kind, p, X, y, w)
        lam, th, per = evaluate(cached(scorer(M, cols)), der, EV, role)
        R["겹"][k] = {"λ": lam, "θ": th, "행": int(len(y)), "shift 행": int(y.sum())}; R["per"].update(per)
    RES["판"][name] = R; tot = {}
    for cc in R["per"].values(): addc(tot, cc)
    print("CELLARM", COND, name, round(tot["sa1.5"] / tot["s"], 5), round(tot["hi"] / tot["h"], 5), round(tot["speech"] / (tot["min"] / 60), 3), tot["fires"], [R["겹"][k]["λ"] for k in range(5)], round(time.time() - tk), flush=True)
# B(VAP 단독 · head 없음) · T8 보조(orig 만)
for name, fn in ([("B", fV0)] + ([("T8aux", None)] if COND == "orig" else [])):
    R = {"겹": {}, "per": {}}
    if name == "T8aux": T8 = pickle.load(open(T8P, "rb")); f = cached(scorer(T8, [1]))
    else: f = cached(fn)
    d_ = v0p(1, 0.7, WAIT)
    for k in range(5):
        lam, th, per = evaluate(f, d_, EV, A["역할"][str(k)]); R["겹"][k] = {"λ": lam, "θ": th}; R["per"].update(per)
    RES["판"][name] = R; tot = {}
    for cc in R["per"].values(): addc(tot, cc)
    print("CELLARM", COND, name, round(tot["sa1.5"] / tot["s"], 5), round(tot["hi"] / tot["h"], 5), round(tot["speech"] / (tot["min"] / 60), 3), tot["fires"], [R["겹"][k]["λ"] for k in range(5)], flush=True)
RES["초"] = round(time.time() - t0); pickle.dump(RES, open(OUT, "wb"), protocol=4)
print("CELLDONE", COND, RES["초"], flush=True)
