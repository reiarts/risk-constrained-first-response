# -*- coding: utf-8 -*-
"""s32bon_cv — 실시간 D′ 화자 묶음 교차검증.
재학습 없음: s32c 의 겹별 동결 F[L=8](확정 사양) · s32b_cv 의 겹별 동결 비교군을 sidecar 특징(x)에 적용 · θ 는 겹의 실시간 cal 영역 · V0+ 규칙은 겹의 실시간 fit 영역.
재생 의미 = calop/base12_online(보류 tick = None · 처음으로 p ≥ θ · 무음당 1회 · 점수 5자리).
모드(phd-vap1-snap · CPU · /work 읽기 전용 · /out = online 산출 폴더):
  qa          : 해시 연쇄 · 원 tick 중복 · 엔진 재생 동치(F6p′·G1′ D′ · base12 V0) · 어댑터 · V0+ 상태기계 · 역할·분모 → s32bon/qa.json + onprep.pkl
  fold <k>    : 겹 k 의 V0+ 규칙(fit) · 모든 군 θ(cal) → s32bon/fold_k.json (outer 미사용)
  freeze      : → s32bon/freeze.json
  score <sha> : outer 채점 · 합친 OOF · 겹별 · bootstrap(seed 20261104 · 1000 · 115성분) · 대비 · 결정식 → s32bon/s32bon_result.json(1회)
"""
import sys, os, json, hashlib, collections, pickle, time, bisect
import numpy as np
MODE = sys.argv[1]; W, O = "/work", "/out"; OUTD = f"{O}/s32bon"; os.makedirs(OUTD, exist_ok=True)
SELF = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def jload(p): return json.load(open(p, encoding="utf-8"))
LIBP = f"{O}/fx/s32b_cv.py"; LIB_SHA = "e36fe12be921c99d2d6a0ab3705b8ab358a5f5dcc8ccb07027b039f3a6e4cacd"
if fsha(LIBP) != LIB_SHA: raise SystemExit("S32BONSTOP s32b_cv 스크립트 해시")
_argv = sys.argv; sys.argv = ["s32b_cv.py", "__lib__"]; L = {"__name__": "s32b_lib", "__file__": LIBP}
try: exec(compile(open(LIBP, encoding="utf-8").read(), LIBP, "exec"), L)
except SystemExit: pass
sys.argv = _argv
import __main__; __main__.HardFDT = L["HardFDT"]
p1, H = L["p1"], L["H"]; A0, B0 = L["A0"], L["B0"]; POLS = ("cont35", "event", "cont10"); DL = (1.0, 1.5, 2.0)
TICKS = {"cal": f"{OUTD}/ticks_cal_x.jsonl", "holdout2": f"{OUTD}/ticks_h2_x.jsonl"}; OLD = {"cal": f"{O}/base12/ticks_D_v0.jsonl", "holdout2": f"{O}/base12/ticks_fixed_v0.jsonl"}
REF = {"cal": f"{W}/h2/events_cal.jsonl", "holdout2": f"{W}/h2/events_holdout2.jsonl"}; MAN = f"{W}/h2/manifest.json"
SPK = {"cal": "calibration(θ 보정 · E5 기사용)", "holdout2": "holdout2 적격(주 평가)"}
ONPREP = f"{OUTD}/onprep.pkl"
def secs(t):
    h, m, s_ = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s_)
def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
# ══ 온라인 prep: 조각별 refs · 분 · 정책별 무음(확인 tick 시각 · x · held · 분류) ══
def build_onprep():
    import soundfile as sf
    man = jload(MAN); P_ALL = []; st = collections.Counter()
    for src in ("cal", "holdout2"):
        files = list(man[SPK[src]]["files"]); FS = set(files)
        refs = collections.defaultdict(list)
        for l in open(REF[src], encoding="utf-8"):
            e = json.loads(l)
            if e["piece"] in FS: refs[e["piece"]].append((e["t"], e["gap"], e["label"]))
        recs = collections.defaultdict(lambda: collections.defaultdict(list))
        for l in open(TICKS[src], encoding="utf-8"):
            r = json.loads(l)
            if r["piece"] not in FS: raise SystemExit(f"S32BONSTOP manifest 밖 조각 {r['piece']}")
            recs[r["piece"]][r["pol"]].append(r)
        jdir = f"{W}/h2/root/val2_train/json" if src == "cal" else f"{W}/h2/root/val2/json"
        for f in files:
            d = json.load(open(f"{jdir}/{f}.json", encoding="utf-8-sig"))
            ru = union([(secs(x["startTime"]), secs(x["endTime"])) for x in d["transcription"]["segments"]] or [(secs(x["startTime"]), secs(x["endTime"])) for x in d["transcription"]["sentences"]])
            i = sf.info(f"{W}/train71517/wav/{f}.wav"); mins = i.frames / i.samplerate / 60.0
            P = {"src": src, "piece": f, "refs": refs.get(f, []), "min": mins, "sil": {}, "spk": None}
            pols_present = set(recs[f].keys())
            if pols_present and pols_present != set(POLS): raise SystemExit(f"S32BONSTOP 정책 일부만 기록 {f} {pols_present}")
            for pol in POLS:
                lst = []
                for r in sorted(recs[f].get(pol, []), key=lambda r: r["sil"]):
                    T = np.array([q[0] for q in r["ticks"]], float); HELD = np.array([bool(q[2]) for q in r["ticks"]])
                    X = np.array([q[6] if q[6] is not None else [np.nan] * 6 for q in r["ticks"]], float)
                    sp = np.zeros(len(T), bool); ri = -np.ones(len(T), np.int64)
                    for k, x in enumerate(T):
                        if ru and ru[0][0] <= x <= ru[-1][1] and any(a <= x < b for a, b in ru): sp[k] = True
                        for j, (t0, g, lab) in enumerate(P["refs"]):
                            if t0 <= x < t0 + g: ri[k] = j; break
                    lst.append({"sil": r["sil"], "e": r["e"], "t": T, "held": HELD, "X": X, "sp": sp, "ri": ri, "stored": [q[1] for q in r["ticks"]]})
                P["sil"][pol] = lst
            st["조각"] += 1; st["기록 없는 조각(원 실행기 기준 무응답)"] += (not pols_present); st["shift"] += sum(1 for *_, lb in P["refs"] if lb == "shift"); st["hold"] += sum(1 for *_, lb in P["refs"] if lb == "hold")
            P_ALL.append(P)
    return P_ALL, dict(st)
# ══ 계수기(정책별 · 무음 목록 · 점수 함수) ══
class OnRegion:
    def __init__(self, pieces, pol, score_fn, derived=None):
        """score_fn(sil) → (n,) 5자리 점수(NaN=None) · held tick 은 None 으로 취급 · derived(t, e, v) → 변환 점수(NaN 허용)."""
        AV, AT, SS, SL = [], [], [], []; self.h = self.s = 0; self.min = 0.0; spL, ridL, labL, latL = [], [], [], []; base = 0; rb = 0
        for P in pieces:
            self.min += P["min"]; nh = sum(1 for *_, lab in P["refs"] if lab == "hold"); self.h += nh; self.s += len(P["refs"]) - nh
            for S in P["sil"][pol]:
                v = score_fn(S); v = np.where(S["held"], np.nan, v)
                if derived is not None: v = derived(S["t"], S["e"], v)
                vv = np.nan_to_num(v, nan=-1.0); cur = -np.inf; keep = []
                for q in range(len(vv)):
                    if vv[q] > cur: cur = vv[q]; keep.append(q)
                n = len(S["t"])
                if keep: SS.append(len(AV)); SL.append(len(keep)); AV.extend(vv[keep].tolist()); AT.extend((base + np.array(keep)).tolist())
                spL.append(S["sp"]); ridL.append(np.where(S["ri"] >= 0, S["ri"] + rb, -1))
                labL.append(np.array([0 if k < 0 else (1 if P["refs"][k][2] == "hold" else 2) for k in S["ri"]], np.int8))
                latL.append(np.array([np.inf if k < 0 else S["t"][i] - P["refs"][k][0] for i, k in enumerate(S["ri"])])); base += n
            rb += len(P["refs"])
        cat = lambda Lx, dt: (np.concatenate(Lx) if Lx else np.zeros(0, dt))
        self.AV = np.array(AV, float); self.AT = np.array(AT, np.int64); self.SS = np.array(SS, np.int64); self.SL = np.array(SL, np.int64)
        self.SP = cat(spL, bool); self.RID = cat(ridL, np.int64); self.LAB = cat(labL, np.int8); self.LAT = cat(latL, float); self.NREF = rb
    def cands(self): return sorted(set(self.AV[self.AV > -0.5].tolist())) + [None]
    def count(self, tau):
        c = {"h": self.h, "s": self.s, "min": self.min}
        if tau is None or len(self.SS) == 0: c.update({"fires": 0, "speech": 0, "hi": 0, "sa1.0": 0, "sa1.5": 0, "sa2.0": 0}); return c
        cnt = np.add.reduceat((self.AV < tau).astype(np.int64), self.SS); fired = cnt < self.SL; tk = self.AT[self.SS[fired] + cnt[fired]]
        c["fires"] = int(len(tk)); c["speech"] = int(self.SP[tk].sum()); lab = self.LAB[tk]; rid = self.RID[tk]; c["hi"] = int(len(np.unique(rid[lab == 1])))
        sm = lab == 2; best = np.full(self.NREF, np.inf); np.minimum.at(best, rid[sm], self.LAT[tk][sm])
        for d in DL: c[f"sa{d}"] = int((best < d).sum())
        return c
    def aggs(self): return [(t, self.count(t)) for t in self.cands()]
def sel(aggs, a, b):
    best = None; nok = 0
    for tau, c in aggs:
        assert c["h"] > 0 and c["s"] > 0 and c["min"] > 0, "구조 분모 0"
        hr = c["hi"] / c["h"]; sph = c["speech"] / (c["min"] / 60); U = c["sa1.5"] / c["s"]; ok = hr <= a + 1e-12 and sph <= b + 1e-9; nok += ok
        if ok and (best is None or U > best["U"] + 1e-15): best = {"θ": tau, "U": U, "hold": hr, "speech/h": sph}
    return best, nok
KEYS = ("h", "s", "min", "fires", "speech", "hi", "sa1.0", "sa1.5", "sa2.0")
def addc(dst, c):
    for k in KEYS:
        if k not in c: raise KeyError(k)
        dst[k] = dst.get(k, 0) + c[k]
# ══ 점수 어댑터 ══
def model_fn(kind, M):
    """kind: 'fdt'(M=분류기) · 'fdtc'(M=(분류기, cols)) · 'lr'(M=(sc, lr)) · 'v0' · 'stored:<arm>'. x 에 NaN 이 있으면 None."""
    def f(S):
        X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan)
        if kind.startswith("stored:"):
            a = kind.split(":")[1]; return np.array([np.nan if d.get(a) is None else d[a] for d in S["stored"]], float)
        if not ok.any(): return out
        Xo = X[ok]
        if kind == "v0": z = 1.0 / (1.0 + np.exp(-Xo[:, 0]))
        elif kind == "fdt": z = p1(M, Xo)
        elif kind == "fdtc": z = p1(M[0], Xo[:, M[1]])
        elif kind == "lr": z = p1(M[1], M[0].transform(Xo))
        out[ok] = np.round(z.astype(float), 5); return out
    return f
def v0p_derived(k, m, wait):
    """실시간 V0+: 실제 확인 tick 중 t ≥ e + max(wait, m) 부터 · 결측/보류(NaN) 는 창을 비움 · 최근 k 개 최솟값 · k 미만은 NaN."""
    st = max(wait, m)
    def f(tt, e, v):
        out = np.full(len(v), np.nan); run = []
        for i in range(len(v)):
            if tt[i] < e + st - 1e-9: continue
            if np.isnan(v[i]): run = []; continue
            run.append(v[i]); run = run[-k:]
            if len(run) == k: out[i] = min(run)
        return out
    return f
WAIT = {"cont35": 0.35, "event": 0.0, "cont10": 0.10}
KM = [(k, m) for k in (1, 2, 3) for m in (0.0, 0.35, 0.7)]
def load_models():
    B32, C32 = f"{O}/s32b", f"{O}/s32c"; fzb = jload(f"{B32}/freeze.json"); fzc = jload(f"{C32}/freeze.json")
    if fsha(f"{B32}/freeze.json") != jload(f"{B32}/s32b_result.json")["freeze sha"]: raise SystemExit("S32BONSTOP s32b freeze")
    if fsha(f"{C32}/freeze.json") != jload(f"{C32}/s32c_result.json")["freeze sha"]: raise SystemExit("S32BONSTOP s32c freeze")
    FB, FC = {}, {}
    for k in range(5):
        if fsha(f"{B32}/fold_{k}.pkl") != fzb[f"fold_{k}"] or fsha(f"{C32}/fold_{k}.pkl") != fzc[f"fold_{k}"]: raise SystemExit(f"S32BONSTOP fold {k} 해시")
        FB[k] = pickle.load(open(f"{B32}/fold_{k}.pkl", "rb")); FC[k] = pickle.load(open(f"{C32}/fold_{k}.pkl", "rb"))
    A = pickle.load(open(f"{B32}/prep.pkl", "rb"))["A"]
    H0 = {"3-2b freeze": fsha(f"{B32}/freeze.json"), "3-2c freeze": fsha(f"{C32}/freeze.json"), "3-2b fold": [fzb[f"fold_{k}"] for k in range(5)], "3-2c fold": [fzc[f"fold_{k}"] for k in range(5)]}
    return FB, FC, A, H0
def arms_for(k, FB, FC):
    m = FB[k]["models"]
    return {"F8": ("fdtc", FC[k]["models"]["F[L=8]"]), "F32": ("fdt", m["F6p"]), "H6p": ("fdt", m["H6p"]), "D6p": ("fdt", m["D6p"]), "B6p": ("fdt", m["B6p"]),
            "L6p": ("lr", m["L6p"]), "G1": ("lr", m["G1"]), "V0": ("v0", None)}
if MODE == "qa":
    t0 = time.time(); q = {"검사": {}, "실패": []}
    # sidecar·원 tick 해시와 원 중복
    sg = jload(f"{OUTD}/sidecar_gate.json")
    for sp_, nm in (("cal", "cal"), ("holdout2", "holdout2")):
        if sg["검사"][nm]["새 파일 sha256"] != fsha(TICKS[sp_]): q["실패"].append(f"sidecar 해시 {sp_}")
        keys = collections.Counter()
        for l in open(OLD[sp_], encoding="utf-8"): r = json.loads(l); keys[(r["piece"], r["pol"], r["sil"])] += 1
        q["검사"][f"원 tick 중복 {sp_}"] = sum(1 for v in keys.values() if v > 1)
        if q["검사"][f"원 tick 중복 {sp_}"]: q["실패"].append(f"원 중복 {sp_}")
    q["검사"]["sidecar_gate 통과"] = sg["통과"]
    if not sg["통과"]: q["실패"].append("sidecar_gate")
    P_ALL, st = build_onprep(); q["검사"]["우주"] = st
    # 엔진 재생 동치: 기존 θ(cal 전체 선택) · holdout2 원계수
    TH31 = jload(f"{O}/cal/cal_theta_online_D.json")["선택"]; C31 = jload(f"{O}/cal/calop_result.json")["절대"]; OB = jload(f"{O}/base12/online_result.json")
    PC = [P for P in P_ALL if P["src"] == "cal"]; PH = [P for P in P_ALL if P["src"] == "holdout2"]
    for arm, refth, refraw in [("F6p", lambda pol: TH31[f"F6p·{pol}"]["θ"], lambda pol: C31[f"D′·F6p·{pol}"]["raw"]), ("G1", lambda pol: TH31[f"G1·{pol}"]["θ"], lambda pol: C31[f"D′·G1·{pol}"]["raw"]),
                               ("V0", lambda pol: OB["V0 선택(cal)"][pol]["θ"], lambda pol: OB["절대"][f"D′·V0·{pol}"]["raw"])]:
        for pol in POLS:
            fn = model_fn(f"stored:{arm}", None); RC = OnRegion(PC, pol, fn); b, nok = sel(RC.aggs(), A0, B0); th = b["θ"] if b else None
            RH = OnRegion(PH, pol, fn); cH = RH.count(refth(pol)); cH2 = RH.count(th); raw = refraw(pol)
            same_cal = all(RC.count(th)[k_] == RC.count(refth(pol))[k_] for k_ in KEYS)  # 후보 집합 차이(prefix-max vs 전 tick)로 θ 숫자만 다를 수 있음 → 계수 동치로 판정
            h2ok = all(int(cH[k_]) == int(raw[k_]) for k_ in raw) and all(int(cH2[k_]) == int(raw[k_]) for k_ in raw)
            ok = same_cal and h2ok
            q["검사"][f"재생 {arm}·{pol}"] = {"cal θ(새·원)": [th, refth(pol)], "θ 숫자 같음": th == refth(pol), "cal 계수 동치": same_cal, "H2 원계수 일치(원 θ·새 θ)": h2ok, "통과": ok}
            if not ok: q["실패"].append(f"재생 {arm}·{pol}")
    # 어댑터: x 로 계산한 gen_v2 F6p/G1/V0 = 기록 점수 · 새 fold 모델 출력 계약
    FB, FC, A, H0 = load_models(); q["참조"] = H0
    S0 = next(S for P in PH for S in P["sil"]["cont35"] if len(S["t"]) > 5)
    v0a = model_fn("v0", None)(S0); v0s = model_fn("stored:V0", None)(S0); q["검사"]["어댑터 V0 = 기록"] = bool(np.allclose(v0a, v0s, atol=5e-6, equal_nan=True))
    for k in range(5):
        for nm, (kind, M) in arms_for(k, FB, FC).items():
            z = model_fn(kind, M)(S0); okz = np.all((z[~np.isnan(z)] >= 0) & (z[~np.isnan(z)] <= 1)) and np.allclose(z, np.round(z, 5), equal_nan=True)
            Sn = dict(S0); Sn["X"] = S0["X"].copy(); Sn["X"][0, 2] = np.nan; zn = model_fn(kind, M)(Sn)
            if not (okz and np.isnan(zn[0])): q["실패"].append(f"어댑터 {nm} 겹{k}")
    if not q["검사"]["어댑터 V0 = 기록"]: q["실패"].append("어댑터 V0")
    q["검사"]["F8 실제 리프·margin·열"] = {k: {"리프(실제 · max 8)": int(len(FC[k]["models"]["F[L=8]"][0]._collect_all_leaf_weights(S0["X"][np.isfinite(S0["X"]).all(1)][:3])[0])), "cfg(margin_min_scale, max_leaves)": FC[k]["info"]["F[L=8]"]["cfg"],
                                            "열": list(FC[k]["models"]["F[L=8]"][1]), "classes_": [int(c) for c in FC[k]["models"]["F[L=8]"][0].classes_]} for k in range(5)}
    for k, v in q["검사"]["F8 실제 리프·margin·열"].items():
        if v["열"] != list(range(6)) or v["classes_"] != [0, 1] or v["리프(실제 · max 8)"] > 8: q["실패"].append(f"F8 사양 겹{k}")
    # 실행기 유실(fail-closed): 로그 조각 수 · 기술 실패 0 · 기록 있는 조각 = 원 tick 의 기록 있는 조각
    for sp_ in ("cal", "holdout2"):
        lg = jload(TICKS[sp_] + ".log.json") if os.path.exists(TICKS[sp_] + ".log.json") else {}; nman = len(jload(MAN)[SPK[sp_]]["files"])
        tf = {kk: v for kk, v in lg.items() if kk.startswith("기술 실패")}
        po = {json.loads(l)["piece"] for l in open(OLD[sp_], encoding="utf-8")}; pn = {json.loads(l)["piece"] for l in open(TICKS[sp_], encoding="utf-8")}
        q["검사"][f"실행기 {sp_}"] = {"로그 조각": lg.get("조각"), "manifest": nman, "기술 실패": tf, "기록 있는 조각(원·새)": [len(po), len(pn)], "같음": po == pn}
        if lg.get("조각") != nman or tf or po != pn: q["실패"].append(f"실행기 유실 {sp_}")
    import sklearn, fuzzydtree
    q["환경 해시"] = {"numpy": np.__version__, "sklearn": sklearn.__version__, "fuzzydtree": getattr(fuzzydtree, "__version__", None), "fuzzydtree _tree.py": fsha(os.path.join(os.path.dirname(fuzzydtree.__file__), "_tree.py")),
                "runner_hold_v0x.py": fsha(f"{O}/fx/runner_hold_v0x.py"), "runner_hold_v0.py": fsha(f"{O}/fx/runner_hold_v0.py"), "sidecar_gate.json": fsha(f"{OUTD}/sidecar_gate.json"),
                "원 tick": {sp_: fsha(OLD[sp_]) for sp_ in OLD}, "새 tick": {sp_: fsha(TICKS[sp_]) for sp_ in TICKS}, "s32b_cv.py": LIB_SHA, "manifest": fsha(MAN),
                "events": {sp_: fsha(REF[sp_]) for sp_ in REF}, "gen_v2.pkl": fsha(f"{W}/h2/gen_v2.pkl"), "t8prime_v2.pkl": fsha(f"{W}/h2/t8prime_v2.pkl"),
                "실행 조건(로그)": {sp_: (jload(TICKS[sp_] + ".log.json").get("조건") if os.path.exists(TICKS[sp_] + ".log.json") else None) for sp_ in TICKS}, "α": A0, "β(계산 상수 = 41/5.365361111111111)": B0, "β 표시값": round(B0, 10)}
    # V0+ 상태기계 합성(보류·결측·새 무음·θ=0·k 미달)
    rng = np.random.default_rng(11); bad = 0
    for _ in range(4000):
        n = int(rng.integers(1, 14)); tt = np.cumsum(rng.uniform(0.05, 0.4, n)); e = float(rng.uniform(-0.3, 0.6)); v = np.round(rng.uniform(0, 1, n), 5); v[rng.random(n) < 0.2] = np.nan
        k_ = int(rng.integers(1, 4)); m_ = float(rng.choice([0, 0.35, 0.7])); wt = float(rng.choice([0, 0.1, 0.35])); th = float(rng.choice([0.0, rng.uniform(0, 1)]))
        cnt = 0; ref = None
        for i in range(n):
            if tt[i] < e + max(wt, m_) - 1e-9: continue
            if np.isnan(v[i]): cnt = 0; continue
            cnt = cnt + 1 if v[i] >= th else 0
            if cnt >= k_: ref = i; break
        d = v0p_derived(k_, m_, wt)(tt, e, v); hit = np.where(np.nan_to_num(d, nan=-1) >= th)[0]; bad += (int(hit[0]) if len(hit) else None) != ref
    q["검사"]["V0+ 상태기계"] = {"불일치": bad, "시행": 4000}
    if bad: q["실패"].append("V0+")
    # 역할·분모
    pre = pickle.load(open(f"{O}/s32b/prep.pkl", "rb"))["P"]; pc_comp = {(x["src"], x["piece"]): x["comp"] for x in pre}  # s32b_cv 전역 화자 성분(같은 배정표)
    for P in P_ALL: P["comp"] = pc_comp[(P["src"], P["piece"])]
    rinfo = {}
    for k in range(5):
        role = A["역할"][str(k)]; cnt = collections.Counter(); den = collections.defaultdict(lambda: collections.Counter())
        for P in P_ALL:
            r_ = role.get(P["comp"], "없음"); cnt[r_] += 1; den[r_]["shift"] += sum(1 for *_, lb in P["refs"] if lb == "shift"); den[r_]["hold"] += sum(1 for *_, lb in P["refs"] if lb == "hold"); den[r_]["분"] += P["min"]
        rinfo[k] = {"조각": dict(cnt), "분모": {r_: {kk: round(v, 3) for kk, v in d.items()} for r_, d in den.items()}, "성분": {r_: len({P["comp"] for P in P_ALL if role.get(P["comp"]) == r_}) for r_ in ("fit", "cal", "outer")},
                    "역할 해시(3-2b 전역 · 이 겹)": hashlib.sha256(json.dumps(role, sort_keys=True, ensure_ascii=False).encode()).hexdigest()}
        if cnt.get("없음"): q["실패"].append(f"역할 없음 겹{k}")
    q["검사"]["역할·분모"] = rinfo; q["검사"]["전체 분모"] = {"조각": len(P_ALL), "성분": len({P["comp"] for P in P_ALL}), "shift": st["shift"], "hold": st["hold"], "시간": round(sum(P["min"] for P in P_ALL) / 60, 4)}
    pm = {(x["src"], x["piece"]): x["min"] for x in pre}; dmin = max(abs(P["min"] - pm[(P["src"], P["piece"])]) for P in P_ALL)
    td = q["검사"]["전체 분모"]; q["검사"]["분모 계약"] = {"조각 1553": td["조각"] == 1553, "성분 115": td["성분"] == 115, "shift 2080": td["shift"] == 2080, "hold 16674": td["hold"] == 16674, "3-2b prep 분 최대차": dmin}
    if not all(v for kk, v in q["검사"]["분모 계약"].items() if kk != "3-2b prep 분 최대차") or dmin > 1e-9: q["실패"].append("분모 계약")
    pickle.dump(P_ALL, open(ONPREP, "wb"), protocol=4); q["onprep sha256"] = fsha(ONPREP)
    q["통과"] = not q["실패"]; q["script"] = SELF; q["초"] = round(time.time() - t0)
    json.dump(q, open(f"{OUTD}/qa.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("S32BONQA", "통과" if q["통과"] else f"실패 {q['실패']}", json.dumps(q["검사"]["전체 분모"], ensure_ascii=False)); sys.exit(0 if q["통과"] else 3)
def qa_ok():
    q = jload(f"{OUTD}/qa.json")
    if not q["통과"] or q["script"] != SELF or q["onprep sha256"] != fsha(ONPREP): raise SystemExit("S32BONSTOP qa")
    return q
if MODE == "fold":
    k = int(sys.argv[2]); out = f"{OUTD}/fold_{k}.json"; assert not os.path.exists(out)
    qa_ok(); P_ALL = pickle.load(open(ONPREP, "rb")); FB, FC, A, H0 = load_models(); role = A["역할"][str(k)]
    fitP = [P for P in P_ALL if role[P["comp"]] == "fit"]; calP = [P for P in P_ALL if role[P["comp"]] == "cal"]
    assert not ({P["comp"] for P in fitP + calP} & {P["comp"] for P in P_ALL if role[P["comp"]] == "outer"})
    R = {"fold": k, "θ": {}, "V0p 규칙": {}, "참조": H0, "script": SELF}; t0 = time.time()
    for nm, (kind, M) in arms_for(k, FB, FC).items():
        for pol in POLS:
            AG = OnRegion(calP, pol, model_fn(kind, M)).aggs(); b, nok = sel(AG, A0, B0)
            R["θ"][f"{nm}|{pol}"] = {"θ": b["θ"] if b else None, "feasible": nok, "유한 후보": len(AG) - 1, "cal": b, "상태": ("유한 θ" if b and b["θ"] is not None else ("None 선택" if b else "feasible 없음"))}
    for pol in POLS:
        best = None; tab = []
        for kk, mm in KM:
            b, nok = sel(OnRegion(fitP, pol, model_fn("v0", None), v0p_derived(kk, mm, WAIT[pol])).aggs(), A0, B0); U = b["U"] if b else -1; tab.append([kk, mm, U])
            if best is None or U > best[2] + 1e-15: best = (kk, mm, U)
        R["V0p 규칙"][pol] = {"선택": best[:2], "표": tab}
        AG = OnRegion(calP, pol, model_fn("v0", None), v0p_derived(best[0], best[1], WAIT[pol])).aggs(); b, nok = sel(AG, A0, B0)
        R["θ"][f"V0p|{pol}"] = {"θ": b["θ"] if b else None, "feasible": nok, "유한 후보": len(AG) - 1, "cal": b, "상태": ("유한 θ" if b and b["θ"] is not None else ("None 선택" if b else "feasible 없음"))}
    R["초"] = round(time.time() - t0); json.dump(R, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("S32BONFOLD", k, fsha(out), R["초"]); sys.exit(0)
if MODE == "freeze":
    q = qa_ok(); fz = {f"fold_{k}": fsha(f"{OUTD}/fold_{k}.json") for k in range(5)}; fz["qa"] = fsha(f"{OUTD}/qa.json"); fz["onprep"] = q["onprep sha256"]; fz["script"] = SELF
    json.dump(fz, open(f"{OUTD}/freeze.json", "w"), indent=1); print("S32BONFREEZE", fsha(f"{OUTD}/freeze.json")); sys.exit(0)
if MODE == "score":
    FZ = sys.argv[2]; out = f"{OUTD}/s32bon_result.json"; assert not os.path.exists(out)
    if fsha(f"{OUTD}/freeze.json") != FZ: raise SystemExit("S32BONSTOP freeze")
    fz = jload(f"{OUTD}/freeze.json"); qa_ok()
    if fz["script"] != SELF or fz["qa"] != fsha(f"{OUTD}/qa.json"): raise SystemExit("S32BONSTOP 참조")
    FO = {}
    for k in range(5):
        if fsha(f"{OUTD}/fold_{k}.json") != fz[f"fold_{k}"]: raise SystemExit("S32BONSTOP fold")
        FO[k] = jload(f"{OUTD}/fold_{k}.json")
    P_ALL = pickle.load(open(ONPREP, "rb")); FB, FC, A, H0 = load_models()
    PER = collections.defaultdict(dict); FT = collections.defaultdict(dict)
    for k in range(5):
        role = A["역할"][str(k)]; byc = collections.defaultdict(list)
        for P in P_ALL:
            if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
        arms = arms_for(k, FB, FC)
        for nm in list(arms) + ["V0p"]:
            for pol in POLS:
                th = FO[k]["θ"][f"{nm}|{pol}"]["θ"]
                if nm == "V0p": fn = model_fn("v0", None); der = v0p_derived(*FO[k]["V0p 규칙"][pol]["선택"], WAIT[pol])
                else: fn = model_fn(*arms[nm]); der = None
                tot = {}
                for c_, Ps in byc.items(): cc = OnRegion(Ps, pol, fn, der).count(th); PER[(nm, pol)][c_] = cc; addc(tot, cc)
                FT[(nm, pol)][k] = tot
    def metr(c):
        Th = c["min"] / 60; hr = c["hi"] / c["h"]; sp = c["speech"] / Th
        return {"U1.0": c["sa1.0"] / c["s"], "U1.5": c["sa1.5"] / c["s"], "U2.0": c["sa2.0"] / c["s"], "hold": hr, "speech/h": sp, "raw": {k_: (round(v, 4) if k_ == "min" else int(v)) for k_, v in c.items()},
                "hold≤α": bool(hr <= A0 + 1e-12), "speech≤β": bool(sp <= B0 + 1e-9), "두 상한 통과": bool(hr <= A0 + 1e-12 and sp <= B0 + 1e-9),
                "시간당": {"응답": c["fires"] / Th, "1.5초 안 성공": c["sa1.5"] / Th, "1.5초 안 못 받은 창": (c["s"] - c["sa1.5"]) / Th, "hold 침입 사건": c["hi"] / Th, "발화 중 응답 시작": c["speech"] / Th}}
    res = {"지위": "노출 자료 탐색 보강(s32bon · 실시간 D′ · 동결 오프라인 head 의 실시간 입력 이전 · 준비시각 기반 인과 재생 · 판단층 추가 계산 지연 미반영) · 독립 확증 아님",
           "freeze sha": FZ, "참조": H0, "합친 OOF": {}, "겹별": {}, "차이(cont35)": {}, "V0p 규칙": {k: FO[k]["V0p 규칙"] for k in range(5)}, "θ 상태": {}}
    for key, cm in PER.items():
        tot = {}
        for cc in cm.values(): addc(tot, cc)
        res["합친 OOF"]["|".join(key)] = metr(tot); res["겹별"]["|".join(key)] = {str(k): {"U1.5": t["sa1.5"] / t["s"], "hold": t["hi"] / t["h"], "speech/h": t["speech"] / (t["min"] / 60), "통과": bool(t["hi"] / t["h"] <= A0 + 1e-12 and t["speech"] / (t["min"] / 60) <= B0 + 1e-9)} for k, t in FT[key].items()}
    res["θ 상태"] = dict(collections.Counter(FO[k]["θ"][x]["상태"] for k in range(5) for x in FO[k]["θ"]))
    comps = sorted(set().union(*[set(cm) for cm in PER.values()])); assert len(comps) == 115, len(comps); rng = np.random.default_rng(20261104); DR = [rng.choice(len(comps), len(comps)) for _ in range(1000)]
    def stat(cm, idx):
        t_ = {}
        for i in idx: addc(t_, cm[comps[i]])
        if t_["s"] == 0 or t_["h"] == 0 or t_["min"] == 0: return None
        return np.array([t_["sa1.5"] / t_["s"], t_["hi"] / t_["h"], t_["speech"] / (t_["min"] / 60)])
    full = np.arange(len(comps))
    pairs = [("F8", x) for x in ("V0", "V0p", "G1", "L6p", "H6p", "D6p", "B6p", "F32")] + [("V0p", "V0")]
    for a_, b_ in pairs:
        Fa, Fb = PER[(a_, "cont35")], PER[(b_, "cont35")]; pt = stat(Fa, full) - stat(Fb, full); Bl = []; inval = 0
        for d in DR:
            sa, sb = stat(Fa, d), stat(Fb, d)
            if sa is None or sb is None: inval += 1; continue
            Bl.append(sa - sb)
        Bm = np.array(Bl); res["차이(cont35)"][f"{a_}−{b_}"] = {**{nm: {"점": float(pt[j]), "L": float(np.percentile(Bm[:, j], 2.5)), "U": float(np.percentile(Bm[:, j], 97.5))} for j, nm in enumerate(("U1.5", "hold", "speech/h"))}, "무효 draw": inval}
    d = res["차이(cont35)"]["V0p−V0"]; v0p = res["합친 OOF"]["V0p|cont35"]
    cond = bool(d["U1.5"]["L"] > 0 and v0p["hold≤α"] and v0p["speech≤β"])
    res["결정식"] = {"(V0+−V0) U1.5 CI 하한": d["U1.5"]["L"], "V0+ hold≤α": v0p["hold≤α"], "V0+ speech≤β": v0p["speech≤β"], "참": cond, "4단계 주 비교군": "V0+" if cond else "V0"}
    res["성분 수"] = len(comps); res["script"] = SELF
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else (list(o) if isinstance(o, tuple) else str(o)))
    print("S32BONDONE", fsha(out), json.dumps(res["결정식"], ensure_ascii=False)); sys.exit(0)
raise SystemExit("모드?")
