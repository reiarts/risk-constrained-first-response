# -*- coding: utf-8 -*-
"""s32b_cv — 화자 묶음 5겹 교차검증(오프라인 · 고정 상류 표현).
모드(phd-vap1-snap · CPU · /work = vap1 작업 폴더(읽기 전용) · /out = online 산출 폴더):
  prep          : 전역 조각 우주(dev·cal·holdout2) · 특징/skip · 화자 연결 성분 · 상류 이력 · 겹·역할 배정 · 행/스트림 입력 → s32b/prep.pkl + prep.json
  qa            : 엔진 동치(원 스트림으로 cal 선택·H2 원계수 재현) · dev 행 동치(gen_v2) · 원 모드 재현(G1′·L6p′·F6p′·L2) · H adapter · V0+ 상태기계 → qa.json(통과 필수)
  fold <k>      : 겹 k 의 적합 영역 학습(inner)·V0+ 규칙 선택 → cal 영역 θ(주·보조 상한) → s32b/fold_k.pkl (outer 미처리)
  freeze        : 다섯 fold 파일 해시 → freeze.json (sha 출력)
  score <sha>   : freeze 재대조 → outer 채점 · 합친 OOF · 겹별 · bootstrap · 운영점 진단 → s32b_result.json(1회)
"""
import sys, os, json, hashlib, collections, pickle, re, math, time
import numpy as np
MODE = sys.argv[1]; W, O = "/work", "/out"; OUTD = f"{O}/s32b"; os.makedirs(OUTD, exist_ok=True)
_a = sys.argv; sys.argv = [sys.argv[0]]; sys.path.insert(0, f"{W}/h2"); os.chdir(f"{W}/h2")
import h2_final as H  # noqa: E402
sys.argv = _a
SELF = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def jload(p): return json.load(open(p, encoding="utf-8"))
POLS = ("cont35", "event", "cont10"); DL = (1.0, 1.5, 2.0)
A0, B0 = 127 / 2448, 41 / 5.365361111111111
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
SRC = {"dev": dict(feat=f"{W}/a33/a33_feat.pkl", split="dev", events=f"{W}/a15/a2_events.jsonl", diar=f"{W}/a15/a15_diar.json", jdir=f"{W}/val2/json", wav=f"{W}/val2/wav", full=f"{W}/base12/dev_full.pkl"),
       "cal": dict(feat=f"{W}/h2/f_cal_feat.pkl", split="calibration", events=f"{W}/h2/events_cal.jsonl", diar=f"{W}/h2/diar_cal.json", jdir=f"{W}/train71517/json", wav=f"{W}/train71517/wav", full=f"{W}/base12/cal_full.pkl", man="calibration(θ 보정 · E5 기사용)", orig=f"{W}/h2/stream_cal.jsonl"),
       "holdout2": dict(feat=f"{W}/h2/f_holdout2_feat.pkl", split="holdout2", events=f"{W}/h2/events_holdout2.jsonl", diar=f"{W}/h2/diar_holdout2.json", jdir=f"{W}/train71517/json", wav=f"{W}/train71517/wav", full=f"{W}/base12/holdout2_full.pkl", man="holdout2 적격(주 평가)", orig=f"{W}/h2/stream_holdout2.jsonl")}
T8P = f"{W}/h2/t8prime_v2.pkl"; MAN = f"{W}/h2/manifest.json"; SPLIT71517 = f"{W}/split_71517.json"
UNION, SCORES = f"{W}/base12/union_texts.jsonl", f"{W}/base12/scores_all.jsonl"
PREP = f"{OUTD}/prep.pkl"
def seal_inputs():
    fs = {}
    for s, d in SRC.items():
        for k in ("feat", "events", "diar", "full"): fs[f"{s} {k}"] = d[k]
        if "orig" in d: fs[f"{s} orig stream"] = d["orig"]
    fs.update({"T8′": T8P, "manifest": MAN, "split_71517": SPLIT71517, "union_texts": UNION, "scores_all": SCORES, "h2_final.py": f"{W}/h2/h2_final.py", "a17b_policy.py": f"{W}/h2/a17b_policy.py", "gen_v2.json": f"{W}/h2/gen_v2.json"})
    return {k: fsha(v) for k, v in sorted(fs.items())}
def secs(t):
    h, m, s_ = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s_)
def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out
SPK = re.compile(r"speaker[a-z]+\d+")  # speakergs(경상)·speakergw(강원) 등 지역 접두 전부
# ══════════════════════ 엔진: 조각 데이터 · 정책 확인 시점 · 계수 ══════════════════════
def piece_ticks(t, diar_segs):
    """a17b: 예측 화자 구간 합집합의 무음 → 정책별 확인 tick index 목록(무음별)."""
    pu = union([(float(a), float(b)) for a, b, _ in diar_segs]); sil = []
    for k in range(len(pu)):
        e = pu[k][1]; end = pu[k + 1][0] if k + 1 < len(pu) else t[-1] + 0.1
        if end > e: sil.append((k, e, end))
    C = {}
    for pol in ("event", "cont35", "cont10", "fix"):
        out = []
        for sid, e, end in sil:
            if pol == "event":
                idx = []
                for tg in (0.35, 0.50, 0.70, 1.00):
                    j = int(np.searchsorted(t, e + tg - 1e-9))
                    if j < len(t) and t[j] < end and (not idx or j > idx[-1]): idx.append(j)
                idx = np.array(idx, int)
            else:
                lo = {"cont35": 0.35, "cont10": 0.10, "fix": 1.00}[pol]
                j0 = int(np.searchsorted(t, e + lo - 1e-9)); j1 = int(np.searchsorted(t, end - 1e-9))
                idx = np.arange(j0, j1) if pol != "fix" else np.arange(j0, min(j0 + 1, j1))
            if len(idx): out.append((sid, float(e), idx))
        C[pol] = out
    return C
def tick_class(t, ru, refs):
    """a17b classify + h2_final Piece 의 참조 창 매칭(첫 일치 ref)."""
    n = len(t); sp = np.zeros(n, bool); ri = -np.ones(n, np.int64)
    for i, x in enumerate(t):
        if ru and ru[0][0] <= x <= ru[-1][1] and any(a <= x < b for a, b in ru): sp[i] = True
        for k, (t0, g, lab) in enumerate(refs):
            if t0 <= x < t0 + g: ri[i] = k; break
    return sp, ri
class Region:
    """조각 집합 위 벡터화 계수기. pieces: prep 조각 dict 목록 · scores(piece)->(n,) 배열(NaN=None) · pol."""
    def __init__(self, pieces, pol, score_fn, derived=None):
        AV, AT, SS, SL = [], [], [], []; self.h = self.s = 0; self.min = 0.0
        sp_l, rlab_l, rlat_l, rid_l = [], [], [], []; base = 0; ref_base = 0; nref_shift = 0
        for P in pieces:
            self.min += P["min"]; nh = sum(1 for *_, lab in P["refs"] if lab == "hold"); self.h += nh; self.s += len(P["refs"]) - nh
            if P["t"] is None: ref_base += len(P["refs"]); continue
            sc = score_fn(P); t = P["t"]
            for sid, e, idx in P["C"][pol]:
                ss = sc[idx]
                if derived is not None: ss = derived(t[idx], e, ss)
                v = np.nan_to_num(ss, nan=-1.0); cur = -np.inf; keep = []
                for q in range(len(v)):
                    if v[q] > cur: cur = v[q]; keep.append(q)
                if not keep: continue
                SS.append(len(AV)); SL.append(len(keep)); AV.extend(v[keep].tolist()); AT.extend((base + idx[keep]).tolist())
            n = len(t); sp_l.append(P["sp"]); ri = P["ri"]
            lab = np.array([0 if k < 0 else (1 if P["refs"][k][2] == "hold" else 2) for k in ri], np.int8)
            lat = np.array([np.inf if k < 0 else t[i] - P["refs"][k][0] for i, k in enumerate(ri)])
            rid_l.append(np.where(ri >= 0, ri + ref_base, -1)); rlab_l.append(lab); rlat_l.append(lat)
            base += n; ref_base += len(P["refs"])
        self.AV = np.array(AV, float); self.AT = np.array(AT, np.int64); self.SS = np.array(SS, np.int64); self.SL = np.array(SL, np.int64)
        cat = lambda L, dt: (np.concatenate(L) if L else np.zeros(0, dt))
        self.SP = cat(sp_l, bool); self.RID = cat(rid_l, np.int64); self.LAB = cat(rlab_l, np.int8); self.LAT = cat(rlat_l, float); self.NREF = ref_base
    def cands(self): return sorted(set(self.AV[self.AV > -0.5].tolist())) + [None]
    def count(self, tau):
        c = {"h": self.h, "s": self.s, "min": self.min}
        if tau is None or len(self.SS) == 0:
            c.update({"fires": 0, "speech": 0, "hi": 0, "sa1.0": 0, "sa1.5": 0, "sa2.0": 0}); return c
        below = (self.AV < tau).astype(np.int64); cnt = np.add.reduceat(below, self.SS); fired = cnt < self.SL
        tk = self.AT[self.SS[fired] + cnt[fired]]
        c["fires"] = int(len(tk)); c["speech"] = int(self.SP[tk].sum())
        lab = self.LAB[tk]; rid = self.RID[tk]
        c["hi"] = int(len(np.unique(rid[lab == 1])))
        sm = lab == 2; best = np.full(self.NREF, np.inf); np.minimum.at(best, rid[sm], self.LAT[tk][sm])
        for d in DL: c[f"sa{d}"] = int((best < d).sum())
        return c
    def aggs(self): return [(tau, self.count(tau)) for tau in self.cands()]
def sel(aggs, a, b):
    best = None; nok = 0
    for tau, c in aggs:
        hr = c["hi"] / c["h"]; sph = c["speech"] / max(1e-9, c["min"] / 60); U = c["sa1.5"] / c["s"]
        ok = hr <= a + 1e-12 and sph <= b + 1e-9; nok += ok
        if ok and (best is None or U > best["U"] + 1e-15): best = {"θ": tau, "U": U, "hold": hr, "speech/h": sph}
    return best, nok
def fix_count(pieces):
    c = collections.Counter({"h": 0, "s": 0, "min": 0.0})
    for P in pieces:
        nh = sum(1 for *_, lab in P["refs"] if lab == "hold"); c["h"] += nh; c["s"] += len(P["refs"]) - nh; c["min"] += P["min"]
        if P["t"] is None: continue
        hit = set(); best = {}
        for sid, e, idx in P["C"]["fix"]:
            j = int(idx[0]); x = P["t"][j]; c["fires"] += 1; c["speech"] += int(P["sp"][j]); k = int(P["ri"][j])
            if k < 0: continue
            t0, g, lab = P["refs"][k]
            if lab == "hold": hit.add(k)
            else: best[k] = min(best.get(k, np.inf), x - t0)
        c["hi"] += len(hit)
        for d in DL: c[f"sa{d}"] += sum(1 for v in best.values() if v < d)
    return dict(c)
def v0p_derived(k, m):
    """V0+ : 확인 시점 중 t ≥ e+m 부터 연속 k 개(결측은 끊김) 모두 θ 이상 ⇔ 최근 k 개 최솟값 ≥ θ. 그 외 NaN."""
    def f(tt, e, ss):
        out = np.full(len(ss), np.nan); run = []
        for i in range(len(ss)):
            if tt[i] < e + m - 1e-9 or np.isnan(ss[i]): run = []; continue
            run.append(ss[i]); run = run[-k:]
            if len(run) == k: out[i] = min(run)
        return out
    return f
# ══════════════════════ 학습기 ══════════════════════
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from fuzzydtree import FuzzyTreeClassifier
class HardFDT(FuzzyTreeClassifier):
    """genuine-hard adapter: 수치 분할의 margin 후보를 {0} 으로만 제한(원 라이브러리 미수정)."""
    def _margin_candidates(self, feat_std, depth=0): return np.asarray([0.0], dtype=np.float64)
GRID = {"F6p": [(m, k) for k in (8, 16, 32) for m in (0.4, 1.0)], "H6p": [8, 16, 32], "D6p": [8, 16, 32], "B6p": [(d, n) for d in (2, 3) for n in (100, 300)]}
def make(arm, cfg):
    if arm == "F6p": return FuzzyTreeClassifier(include_hard_splits=False, max_depth=6, min_samples_leaf=20, random_state=20261103, margin_min_scale=cfg[0], max_leaves=cfg[1])
    if arm == "H6p": return HardFDT(include_hard_splits=False, max_depth=6, min_samples_leaf=20, random_state=20261103, margin_min_scale=0.4, max_leaves=cfg)
    if arm == "D6p": return DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=20, random_state=20261103, max_leaf_nodes=cfg)
    if arm == "B6p": return GradientBoostingClassifier(loss="log_loss", learning_rate=0.05, subsample=1.0, min_samples_leaf=20, max_features=None, n_iter_no_change=None, random_state=20261103, max_depth=cfg[0], n_estimators=cfg[1])
def p1(clf, X):
    P = clf.predict_proba(X); j = list(clf.classes_).index(1); return np.clip(P[:, j], 1e-6, 1 - 1e-6)
def inner_choose(X, y, w, g, arm):
    cs = sorted(set(g.tolist())); r2 = np.random.default_rng(20261103); pm = [cs[i] for i in r2.permutation(len(cs))]
    half = [set(pm[: len(pm) // 2]), set(pm[len(pm) // 2:])]; scores = []
    for cfg in GRID[arm]:
        ll = []
        for hset in half:
            te = np.array([x in hset for x in g]); tr = ~te
            ll.append(log_loss(y[te], p1(make(arm, cfg).fit(X[tr], y[tr], sample_weight=w[tr]), X[te]), labels=[0, 1], sample_weight=w[te]))
        scores.append(float(np.mean(ll)))
    k = int(np.argmin(scores)); return GRID[arm][k], [round(x, 6) for x in scores]
def tree_margins(clf):
    out = []; st = [getattr(clf, "tree_", None)]
    while st:
        nd = st.pop()
        if nd is None: continue
        if getattr(nd, "left", None) is None and getattr(nd, "right", None) is None: continue
        out.append(float(getattr(nd, "margin", 0) or 0)); st += [nd.left, nd.right]
    return out
def fit_lr(X, y, w, weighted_scaler=True, rs=None):
    sc = StandardScaler().fit(X, sample_weight=w) if weighted_scaler else StandardScaler().fit(X)
    kw = {"C": 1, "max_iter": 3000}
    if rs is not None: kw["random_state"] = rs
    lr = LogisticRegression(**kw).fit(sc.transform(X), y, sample_weight=w if weighted_scaler else None); return sc, lr
# ══════════════════════ prep ══════════════════════
def build_prep():
    import soundfile as sf
    man = jload(MAN); T8 = pickle.load(open(T8P, "rb"))
    U = {}
    for l in open(UNION, encoding="utf-8"): r = json.loads(l); U[r["text"]] = r["id"]
    S = {}
    for l in open(SCORES, encoding="utf-8"): r = json.loads(l); S[r["id"]] = r
    P_ALL = []; info = {"원천": {}}
    for src, d in SRC.items():
        D = pickle.load(open(d["feat"], "rb")); feats = {p["piece"]: p for p in D["pieces"] if p["split"] == d["split"]}; texts = D["texts"]
        t8z = np.r_[0.0, lg(T8["model"].predict_proba(T8["vec"].transform(texts[1:]))[:, 1])]
        F = pickle.load(open(d["full"], "rb")); FR = {p["piece"]: p["rows"] for p in F["pieces"]}; TF = F["texts_full"]
        refs = collections.defaultdict(list); ev_split = {}
        for l in open(d["events"], encoding="utf-8"):
            e = json.loads(l); refs[e["piece"]].append((e["t"], e["gap"], e["label"])); ev_split[e["piece"]] = e.get("split")
        if "man" in d: univ = list(man[d["man"]]["files"])
        else: univ = [p["piece"] for p in D["pieces"] if p["split"] == d["split"]] + sorted({p for p, s_ in ev_split.items() if s_ == "dev"} - set(feats))  # 원 특징 파일 순서 유지(원 모드 재현)
        if len(set(univ)) != len(univ): raise SystemExit(f"UNIV_DUP {src}")
        extra = set(feats) - set(univ)
        if extra: raise SystemExit(f"FEAT_OUTSIDE_UNIV {src} {len(extra)}")
        diar = json.load(open(d["diar"]))["full"]
        skip_expect = None
        if "orig" in d:
            skip_expect = set()
            for l in open(d["orig"], encoding="utf-8"):
                r = json.loads(l)
                if "skip" in r: skip_expect.add(r["piece"])
            miss = set(univ) - set(feats)
            if miss != skip_expect: raise SystemExit(f"SKIP_SET_MISMATCH {src} 특징없음 {len(miss)} 원 skip {len(skip_expect)}")
        st = collections.Counter()
        for f in univ:
            wav = sf.info(f"{d['wav']}/{f}.wav"); mins = wav.frames / wav.samplerate / 60.0
            P = {"src": src, "piece": f, "spk": sorted(set(SPK.findall(f))), "refs": refs.get(f, []), "min": mins, "t": None, "pair": None}
            if f in feats:
                p = feats[f]; rows = p["rows"]; t = np.array([r[0] for r in rows], float); P["t"] = t; P["pair"] = p["pair"]
                s = np.array([np.nan if r[1] is None else float(r[1]) for r in rows]); valid = np.array([(r[1] is not None and r[3] is not None) for r in rows])
                X = np.full((len(rows), 6), np.nan)
                for i, r in enumerate(rows):
                    if valid[i]: X[i] = [float(lg(r[1])), float(t8z[r[3]])] + list(r[4])
                fr = FR[f]; L2 = np.full((len(rows), 7), np.nan); empt = 0
                for i, r in enumerate(rows):
                    if not valid[i]: continue
                    fid = fr[i][2]
                    if fid is None: raise SystemExit(f"FULL_ROW_MISSING {src} {f} {i}")
                    tx = TF[fid]
                    if not tx: q = (0.5, 1); empt += 1
                    else:
                        uid = U.get(tx)
                        if uid is None or uid not in S: raise SystemExit(f"SCORE_MISSING {src} {f} {i}")
                        q = (S[uid]["p"], 0)
                    L2[i] = [float(lg(r[1])), float(lg(q[0])), float(q[1])] + list(r[4])
                st["빈 글 행"] += empt
                P.update({"s": s, "valid": valid, "X": X, "L2": L2})
                d_ = json.load(open(f"{d['jdir']}/{f}.json", encoding="utf-8-sig"))
                ru = union([(secs(x["startTime"]), secs(x["endTime"])) for x in d_["transcription"]["segments"]] or [(secs(x["startTime"]), secs(x["endTime"])) for x in d_["transcription"]["sentences"]])
                P["C"] = piece_ticks(t, diar[f]); P["sp"], P["ri"] = tick_class(t, ru, P["refs"])
            P_ALL.append(P); st["조각"] += 1; st["특징 있음"] += P["t"] is not None; st["shift"] += sum(1 for *_, lb in P["refs"] if lb == "shift"); st["hold"] += sum(1 for *_, lb in P["refs"] if lb == "hold")
        st["분"] = round(sum(P["min"] for P in P_ALL if P["src"] == src), 3); st["예정 skip(원 스트림)"] = (len(skip_expect) if skip_expect is not None else "dev: 원 스트림 없음 · 특징 없음 = skip")
        info["원천"][src] = dict(st)
    # 전역 화자 연결 성분
    par = {}
    def fnd(x):
        while par.setdefault(x, x) != x: par[x] = par[par[x]]; x = par[x]
        return x
    nos = [P["piece"] for P in P_ALL if len(P["spk"]) < 1]
    if nos: raise SystemExit(f"NO_SPEAKER {len(nos)} {nos[:3]}")
    for P in P_ALL:
        for a in P["spk"][1:]: par[fnd(P["spk"][0])] = fnd(a)
        fnd(P["spk"][0])
    for P in P_ALL: P["comp"] = fnd(P["spk"][0])
    comps = sorted({P["comp"] for P in P_ALL}); info["전역 성분"] = len(comps)
    info["원천별 성분"] = {s: len({P["comp"] for P in P_ALL if P["src"] == s}) for s in SRC}
    info["원천 넘는 성분"] = sum(1 for c in comps if len({P["src"] for P in P_ALL if P["comp"] == c}) > 1)
    # 상류 직접 학습 중첩: T8′ fit_pool · VAP 적응 train
    fp = set(); [fp.update(SPK.findall(f)) for f in jload(MAN)["fit_pool(T8′ 학습)"]["files"]]
    sp71 = jload(SPLIT71517); vtr = set(); trn = None
    if isinstance(sp71, dict):
        if "train" in sp71:
            trn = sp71["train"]
            if isinstance(trn, dict): trn = trn.get("files", trn.get("pieces", list(trn)))
        elif all(isinstance(v, str) for v in list(sp71.values())[:50]): trn = [k for k, v in sp71.items() if v == "train"]
        elif all(isinstance(v, dict) and "split" in v for v in list(sp71.values())[:50]): trn = [k for k, v in sp71.items() if v["split"] == "train"]
    if not trn: raise SystemExit(f"SPLIT71517_FORMAT {list(sp71)[:8] if isinstance(sp71, dict) else type(sp71)}")
    trn = [x if isinstance(x, str) else json.dumps(x) for x in trn]
    [vtr.update(SPK.findall(f)) for f in trn]
    cspk = collections.defaultdict(set)
    for P in P_ALL: cspk[P["comp"]].update(P["spk"])
    t8_over = sorted(c for c in comps if cspk[c] & fp); vap_over = sorted(c for c in comps if cspk[c] & vtr)
    info["상류 직접 학습 중첩"] = {"T8′ fit_pool 성분": len(t8_over), "T8′ fit_pool 화자": len(set().union(*[cspk[c] for c in t8_over]) & fp) if t8_over else 0,
                                "VAP 적응 train 성분": len(vap_over), "VAP train 화자 수": len(vtr), "fit_pool 화자 수": len(fp)}
    excl = set(t8_over) | set(vap_over); info["clean-pool 제외 성분"] = sorted(excl)
    info["clean-pool 제외 조각"] = sum(1 for P in P_ALL if P["comp"] in excl)
    clean = [c for c in comps if c not in excl]
    # 겹 배정(결정적 탐욕 · 원천 시간 벡터)
    hrs = {c: {"dev": 0.0, "tr": 0.0} for c in clean}
    for P in P_ALL:
        if P["comp"] in hrs: hrs[P["comp"]]["dev" if P["src"] == "dev" else "tr"] += P["min"] / 60
    tot = {k: sum(h[k] for h in hrs.values()) for k in ("dev", "tr")}
    order = sorted(clean, key=lambda c: (-(hrs[c]["dev"] + hrs[c]["tr"]), c))
    def assign(cs, shares):
        B = [{"dev": 0.0, "tr": 0.0} for _ in shares]; out = {}
        T = {k: sum(hrs[c][k] for c in cs) for k in ("dev", "tr")}
        for c in sorted(cs, key=lambda c: (-(hrs[c]["dev"] + hrs[c]["tr"]), c)):
            def score(b): return sum((B[b][k] + hrs[c][k]) / max(1e-9, shares[b] * T[k]) for k in ("dev", "tr") if T[k] > 0 and hrs[c][k] > 0)  # 그 성분이 가진 원천만(1차 prep: 다른 원천 부하가 섞여 2:1 이 1:1 로 틀어짐 → 수정)
            bb = min(range(len(shares)), key=lambda b: (score(b), sum(B[b].values()), b)); out[c] = bb
            for k in ("dev", "tr"): B[bb][k] += hrs[c][k]
        return out, B
    fold_of, FB = assign(clean, [0.2] * 5)
    roles = {}
    for k in range(5):
        pool = [c for c in clean if fold_of[c] != k]; rr, RB = assign(pool, [2 / 3, 1 / 3]); roles[k] = {c: ("fit" if v == 0 else "cal") for c, v in rr.items()}
        roles[k].update({c: "outer" for c in clean if fold_of[c] == k}); info[f"겹 {k} 역할 시간"] = {"fit": RB[0], "cal": RB[1], "outer": FB[k]}
    info["겹 시간"] = FB
    assign_tbl = {"성분→겹": fold_of, "역할": {str(k): v for k, v in roles.items()}, "제외": sorted(excl)}
    info["배정 sha256"] = hashlib.sha256(json.dumps(assign_tbl, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return P_ALL, assign_tbl, info
# ══════════════════════ 행(학습) ══════════════════════
def pol_rows(P):
    """h2_gen 정책 행 계약(cont35 · 사건당 1 · speech 구간당 1)."""
    out = []; cnt = collections.Counter()
    if P["t"] is None: return out, cnt
    ev = collections.defaultdict(list); spr = collections.defaultdict(list)
    for sid, e, idx in P["C"]["cont35"]:
        for j in idx:
            if not P["valid"][j]: cnt["특징 없음"] += 1; continue
            if P["sp"][j]: spr[sid].append(j); continue
            k = int(P["ri"][j])
            if k < 0: cnt["mask(그 밖·검열)"] += 1; continue
            t0, g, lab = P["refs"][k]
            if lab == "shift":
                if P["t"][j] - t0 < 1.5: ev[k].append((j, 1))
                else: cnt["mask(shift 기한 뒤)"] += 1
            else: ev[k].append((j, 0))
    for k, lst in ev.items():
        for j, y in lst: out.append((j, y, 1.0 / len(lst))); cnt["사건 행 y=%d" % y] += 1
    for sid, lst in spr.items():
        for j in lst: out.append((j, 0, 1.0 / len(lst))); cnt["speech 행"] += 1
    return out, cnt
def ref_rows(P):
    out = []
    if P["t"] is None: return out
    for t0, g, lab in P["refs"]:
        j = int(np.searchsorted(P["t"], t0 + 0.3 - 1e-9))
        if j < len(P["t"]) and P["valid"][j]: out.append((j, int(lab == "shift"), 1.0))
    return out
def stack(pieces, rowfn, key="X", group="comp"):
    X, y, w, g = [], [], [], []
    for P in pieces:
        rr = rowfn(P); rr = rr[0] if isinstance(rr, tuple) else rr
        for j, yy, ww in rr: X.append(P[key][j]); y.append(yy); w.append(ww); g.append(P[group])
    return np.array(X, float), np.array(y, int), np.array(w, float), np.array(g, object)
def scores_of(arm, M):
    """학습된 head → 조각 점수 함수(반올림 5 · 무효 NaN)."""
    def f(P):
        out = np.full(len(P["t"]), np.nan)
        if arm == "V0": m = ~np.isnan(P["s"]); out[m] = np.round(P["s"][m], 5); return out
        key = "L2" if arm == "L2" else "X"; m = P["valid"]
        if not m.any(): return out
        Xv = P[key][m]
        if arm in ("G1", "L6p", "L2"): sc, lr = M; z = p1(lr, sc.transform(Xv))
        else: z = p1(M, Xv)
        out[m] = np.round(z.astype(float), 5); return out
    return f
# ══════════════════════ 실행 ══════════════════════
if MODE == "prep":
    t0 = time.time(); P_ALL, A, info = build_prep()
    dev = [P for P in P_ALL if P["src"] == "dev"]; rows, cnt = [], collections.Counter()
    for P in dev:
        r, c = pol_rows(P); rows += r; cnt.update(c)
    info["dev 정책 행"] = len(rows); info["dev 정책 행 통계"] = dict(cnt); info["dev 정책 가중 합"] = round(sum(r[2] for r in rows), 3); info["dev 참조 행"] = sum(len(ref_rows(P)) for P in dev)
    info["입력 해시"] = seal_inputs(); info["script"] = SELF; info["초"] = round(time.time() - t0)
    pickle.dump({"P": P_ALL, "A": A}, open(PREP, "wb"), protocol=4); info["prep.pkl sha256"] = fsha(PREP)
    json.dump(info, open(f"{OUTD}/prep.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("S32BPREP", json.dumps({k: v for k, v in info.items() if not k.startswith("겹 ")}, ensure_ascii=False, default=str)[:3000]); sys.exit(0)
def load_prep():
    pi = jload(f"{OUTD}/prep.json")
    if fsha(PREP) != pi["prep.pkl sha256"] or pi["입력 해시"] != seal_inputs(): print("S32BSTOP prep 입력 해시 불일치"); sys.exit(5)
    D = pickle.load(open(PREP, "rb")); return D["P"], D["A"], pi
def read_stream(path):
    M = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if "rows" in r: M[r["piece"]] = (np.array([q[0] for q in r["rows"]], float), np.array([np.nan if q[1] is None else q[1] for q in r["rows"]], float))
    return M
if MODE == "qa":
    P_ALL, A, pi = load_prep(); q = {"검사": {}, "실패": []}
    def fail(k, v): q["검사"][k] = v; q["실패"].append(k)
    # 1) dev 행 동치(gen_v2)
    g2 = jload(f"{W}/h2/gen_v2.json"); okrow = (pi["dev 정책 행"] == g2["정책 행"] and pi["dev 참조 행"] == g2["참조 행"] and all(pi["dev 정책 행 통계"].get(k, 0) == v for k, v in g2["정책 행 통계"].items()))
    q["검사"]["dev 행 = gen_v2"] = {"새": [pi["dev 정책 행"], pi["dev 참조 행"], pi["dev 정책 행 통계"], pi["dev 정책 가중 합"]], "원": [g2["정책 행"], g2["참조 행"], g2["정책 행 통계"]], "일치": okrow}
    if not okrow: q["실패"].append("dev 행")
    # 2) 엔진 동치: 원 스트림 점수로 cal 선택·H2 원계수 재현
    ct = jload(f"{W}/h2/cal_theta.json")["선택"]; hr = jload(f"{W}/h2/holdout2_result.json")["결과"]
    cv0 = jload(f"{W}/base12/base12_cal_v0.json")["선택"]; hv0 = jload(f"{W}/base12/base12_holdout_v0.json")["결과"]; cl2 = jload(f"{W}/base12/base12_cal_l2.json")["선택"]; hl2 = jload(f"{W}/base12/base12_holdout_l2.json")["결과"]
    src_files = {"F6p": (f"{W}/h2/s_cal_F6p_oof.jsonl", f"{W}/h2/s_holdout2_F6p_oof.jsonl", ct, hr), "V0": (f"{W}/base12/s_cal_V0_oof.jsonl", f"{W}/base12/s_holdout2_V0_oof.jsonl", cv0, hv0), "L2": (f"{W}/base12/s_cal_L2_oof.jsonl", f"{W}/base12/s_holdout2_L2_oof.jsonl", cl2, hl2)}
    PC = [P for P in P_ALL if P["src"] == "cal"]; PH = [P for P in P_ALL if P["src"] == "holdout2"]
    for arm, (fc, fh, cs, hs) in src_files.items():
        Mc, Mh = read_stream(fc), read_stream(fh)
        tbad = sum(1 for P in PC + PH if P["t"] is not None and not np.array_equal((Mc if P["src"] == "cal" else Mh)[P["piece"]][0], P["t"]))
        fn = lambda P: (Mc if P["src"] == "cal" else Mh)[P["piece"]][1]
        for pol in POLS:
            b, nok = sel(Region(PC, pol, fn).aggs(), A0, B0); o = cs[f"{arm}·{pol}"]
            of = o.get("feasible 수", o.get("feasible 수(None 포함)")); th_ok = (b["θ"] if b else None) == o["θ"] and (of is None or nok == of)
            cH = Region(PH, pol, fn).count(b["θ"] if b else None); raw = hs[f"{arm}·{pol}"]["raw"]; raw_ok = all(int(cH[k]) == int(raw[k]) for k in raw)
            q["검사"][f"엔진 {arm}·{pol}"] = {"θ": [b["θ"] if b else None, o["θ"]], "feasible": [nok, of], "H2 원계수 일치": raw_ok, "t 격자 불일치 조각": tbad}
            if not (th_ok and raw_ok and tbad == 0): q["실패"].append(f"엔진 {arm}·{pol}")
    # 3) 원 모드 재현(dev 학습 → cal/H2 스트림)
    dev = [P for P in P_ALL if P["src"] == "dev"]
    Xp, yp, wp, gp = stack(dev, pol_rows, group="pair"); Xr, yr, wr, gr = stack(dev, ref_rows, group="pair"); XL, yL, wL, gL = stack(dev, ref_rows, key="L2", group="pair")
    cfg, ll = inner_choose(Xp, yp, wp, gp, "F6p"); F = make("F6p", cfg).fit(Xp, yp, sample_weight=wp)
    q["검사"]["원 모드 F 선택"] = {"cfg": list(cfg), "inner": ll, "원": [0.4, 16]}
    if list(cfg) != [0.4, 16]: q["실패"].append("원 모드 F 선택")
    heads = {"F6p": F, "L6p": fit_lr(Xp, yp, wp), "G1": fit_lr(Xr, yr, wr), "L2": fit_lr(XL[:, :7], yL, wL, weighted_scaler=False, rs=0)}
    for arm, M in heads.items():
        base = f"{W}/h2/s_%s_{arm}_oof.jsonl" if arm != "L2" else f"{W}/base12/s_%s_L2_oof.jsonl"
        bad = 0; nrow = 0
        for src_ in ("cal", "holdout2"):
            Ms = read_stream(base % src_); fn = scores_of(arm, M)
            for P in (PC if src_ == "cal" else PH):
                if P["t"] is None: continue
                a_ = fn(P); b_ = Ms[P["piece"]][1]; nrow += len(a_)
                bad += int(np.sum(~((np.isnan(a_) & np.isnan(b_)) | (np.abs(a_ - b_) < 5e-6))))
        q["검사"][f"원 모드 {arm} 스트림"] = {"불일치 행": bad, "행": nrow}
        if bad: q["실패"].append(f"원 모드 {arm}")
    # 4) H adapter
    try:
        Hm = make("H6p", 16).fit(Xp, yp, sample_weight=wp); mg = tree_margins(Hm); ph = p1(Hm, Xp)
        rng = np.random.default_rng(1); Z = Xp[rng.choice(len(Xp), 2000)] + rng.normal(0, 0.01, (2000, 6)); pz = p1(Hm, Z); Pf = Hm.predict_proba(Z)
        hok = bool(len(mg) > 0 and all(m == 0 for m in mg) and np.isfinite(ph).all() and np.isfinite(pz).all() and len(np.unique(np.round(np.r_[ph, pz], 9))) <= len(mg) + 1 and np.allclose(Pf.sum(1), 1))
        q["검사"]["H adapter"] = {"내부 노드": len(mg), "margin≠0": sum(1 for m in mg if m != 0), "고유 출력(합성)": int(len(np.unique(pz))), "리프 수 상한": len(mg) + 1, "통과": bool(hok)}
    except Exception as ex:
        hok = False; q["검사"]["H adapter"] = {"예외": repr(ex)[:300], "통과": False}
    q["H 성립"] = bool(hok)
    # 5) V0+ 상태기계 합성 동치
    rng = np.random.default_rng(7); badv = 0
    for _ in range(3000):
        n = int(rng.integers(1, 12)); tt = np.cumsum(rng.uniform(0.05, 0.4, n)); e = float(rng.uniform(-0.2, 0.5)); ss = rng.uniform(0, 1, n); ss[rng.random(n) < 0.15] = np.nan
        k = int(rng.integers(1, 4)); m = float(rng.choice([0, 0.35, 0.7])); th = float(rng.uniform(0, 1))
        cnt = 0; ref = None
        for i in range(n):
            if tt[i] < e + m - 1e-9 or np.isnan(ss[i]): cnt = 0; continue
            cnt = cnt + 1 if ss[i] >= th else 0
            if cnt >= k: ref = i; break
        d = v0p_derived(k, m)(tt, e, ss); hit = np.where(np.nan_to_num(d, nan=-1) >= th)[0]; got = int(hit[0]) if len(hit) else None
        badv += got != ref
    q["검사"]["V0+ 상태기계"] = {"불일치": badv, "시행": 3000}
    if badv: q["실패"].append("V0+")
    q["통과"] = not q["실패"]; q["prep"] = pi["prep.pkl sha256"]; q["script"] = SELF
    json.dump(q, open(f"{OUTD}/qa.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("S32BQA", "통과" if q["통과"] else f"실패 {q['실패']}", "H 성립" if q["H 성립"] else "H 미성립"); sys.exit(0 if q["통과"] else 3)
ARMS_FIT = ["F6p", "H6p", "D6p", "B6p", "L6p", "G1", "L2"]; ARMS_SEL = ARMS_FIT + ["V0", "V0p"]
if MODE == "fold":
    k = int(sys.argv[2]); out = f"{OUTD}/fold_{k}.pkl"; assert not os.path.exists(out), "fold 결과가 이미 있음"
    qa = jload(f"{OUTD}/qa.json")
    P_ALL, A, pi = load_prep()
    if not qa["통과"] or qa["prep"] != pi["prep.pkl sha256"]: print("S32BSTOP qa 미통과/불일치"); sys.exit(5)
    role = A["역할"][str(k)]; fitP = [P for P in P_ALL if role.get(P["comp"]) == "fit"]; calP = [P for P in P_ALL if role.get(P["comp"]) == "cal"]
    t0 = time.time(); R = {"fold": k, "models": {}, "info": {}, "θ": {}, "V0p 규칙": {}, "상한": {}}
    arms = [a for a in ARMS_FIT if a != "H6p" or qa["H 성립"]]
    Xp, yp, wp, gp = stack(fitP, pol_rows); Xr, yr, wr, gr = stack(fitP, ref_rows); XL, yL, wL, _ = stack(fitP, ref_rows, key="L2")
    R["info"]["행"] = {"정책": int(len(yp)), "정책 가중 합": round(float(wp.sum()), 2), "참조": int(len(yr)), "L2": int(len(yL)), "적합 성분": len(set(gp.tolist()))}
    for arm in arms:
        ta = time.time()
        try:
            if arm in ("F6p", "H6p", "D6p", "B6p"):
                cfg, ll = inner_choose(Xp, yp, wp, gp, arm); M = make(arm, cfg).fit(Xp, yp, sample_weight=wp); R["info"][arm] = {"cfg": cfg, "inner": ll}
                if arm == "H6p":
                    mg = tree_margins(M); R["info"][arm]["margin≠0"] = sum(1 for m in mg if m != 0)
                    if R["info"][arm]["margin≠0"]: raise RuntimeError("H 겹 모델 margin≠0")
            elif arm == "L6p": M = fit_lr(Xp, yp, wp)
            elif arm == "G1": M = fit_lr(Xr, yr, wr)
            elif arm == "L2": M = fit_lr(XL, yL, wL, weighted_scaler=False, rs=0)
            R["models"][arm] = M; R["info"].setdefault(arm, {})["fit 초"] = round(time.time() - ta, 1)
        except Exception as ex:
            if arm == "H6p": R["info"]["H6p"] = {"미성립": repr(ex)[:300]}; continue
            raise
    # 보조 상한(학습 영역 = fit ∪ cal): α = 고정 침묵 hold 침입률 · β = V0 event τ0.24 발화 중 응답 시작/h
    tr = fitP + calP; fx = fix_count(tr); cv = Region(tr, "event", scores_of("V0", None)).count(0.24)
    R["상한"] = {"주": [A0, B0], "보조": [fx["hi"] / fx["h"], cv["speech"] / (cv["min"] / 60)]}
    # V0+ 규칙(적합 영역 · 정책별)
    for pol in POLS:
        best = None; tab = []
        for kk in (1, 2, 3):
            for m in (0.0, 0.35, 0.7):
                b, nok = sel(Region(fitP, pol, scores_of("V0", None), v0p_derived(kk, m)).aggs(), A0, B0); U = b["U"] if b else -1; tab.append([kk, m, U])
                if best is None or U > best[2] + 1e-15: best = (kk, m, U)
        R["V0p 규칙"][pol] = {"선택": best[:2], "표": tab}
    # cal θ(주·보조)
    for arm in [a for a in ARMS_SEL if a in R["models"] or a in ("V0", "V0p")]:
        for pol in POLS:
            der = v0p_derived(*R["V0p 규칙"][pol]["선택"]) if arm == "V0p" else None
            fn = scores_of("V0" if arm == "V0p" else arm, R["models"].get(arm))
            AG = Region(calP, pol, fn, der).aggs()
            for cap, (a_, b_) in R["상한"].items():
                b, nok = sel(AG, a_, b_)
                R["θ"][f"{arm}|{pol}|{cap}"] = {"θ": b["θ"] if b else None, "feasible": nok, "유한 후보": len(AG) - 1, "cal": b, "상태": ("유한 θ" if b and b["θ"] is not None else ("None 선택" if b else "feasible 없음"))}
    R["초"] = round(time.time() - t0); R["prep"] = pi["prep.pkl sha256"]; R["script"] = SELF
    pickle.dump(R, open(out, "wb"), protocol=4); print("S32BFOLD", k, fsha(out), R["초"], json.dumps(R["info"], default=str)[:600]); sys.exit(0)
if MODE == "freeze":
    fz = {f"fold_{k}": fsha(f"{OUTD}/fold_{k}.pkl") for k in range(5)}; fz["prep"] = jload(f"{OUTD}/prep.json")["prep.pkl sha256"]; fz["qa"] = fsha(f"{OUTD}/qa.json"); fz["script"] = SELF
    json.dump(fz, open(f"{OUTD}/freeze.json", "w"), indent=1); print("S32BFREEZE", fsha(f"{OUTD}/freeze.json")); sys.exit(0)
if MODE == "score":
    FZ = sys.argv[2]; out = f"{OUTD}/s32b_result.json"; assert not os.path.exists(out), "결과가 이미 있음(한 번만)"
    if fsha(f"{OUTD}/freeze.json") != FZ: print("S32BSTOP freeze sha 불일치"); sys.exit(6)
    fz = jload(f"{OUTD}/freeze.json"); P_ALL, A, pi = load_prep()
    for k in range(5):
        if fsha(f"{OUTD}/fold_{k}.pkl") != fz[f"fold_{k}"]: print("S32BSTOP fold 해시"); sys.exit(6)
    FO = {k: pickle.load(open(f"{OUTD}/fold_{k}.pkl", "rb")) for k in range(5)}
    res = {"지위": "노출 자료 탐색 보강(s32b · 오프라인 · 고정 상류 표현 CV) · 독립 확증 아님", "freeze sha": FZ, "prep": pi["prep.pkl sha256"], "겹": {}, "합친 OOF": {}, "차이(cont35)": {}, "운영점 진단": {}, "V0p 규칙": {}, "상한": {}, "H 성립": jload(f"{OUTD}/qa.json")["H 성립"]}
    PER = collections.defaultdict(dict)  # (arm,pol,cap) -> comp -> counts
    def addc(dst, c):
        for kk in ("h", "s", "min", "fires", "speech", "hi", "sa1.0", "sa1.5", "sa2.0"): dst[kk] = dst.get(kk, 0) + c.get(kk, 0)
    def metr(c):
        Th = c["min"] / 60; return {"U1.0": c["sa1.0"] / c["s"], "U1.5": c["sa1.5"] / c["s"], "U2.0": c["sa2.0"] / c["s"], "hold": c["hi"] / c["h"], "speech/h": c["speech"] / Th,
                                    "시간당": {"응답": c["fires"] / Th, "1.5초 안 성공": c["sa1.5"] / Th, "1.5초 안 못 받은 창": (c["s"] - c["sa1.5"]) / Th, "hold 침입 사건": c["hi"] / Th, "발화 중 응답 시작": c["speech"] / Th}, "raw": {k_: (round(v, 4) if k_ == "min" else int(v)) for k_, v in c.items()}}
    for k in range(5):
        R = FO[k]; role = A["역할"][str(k)]; outP = [P for P in P_ALL if role.get(P["comp"]) == "outer"]; res["V0p 규칙"][k] = R["V0p 규칙"]; res["상한"][k] = R["상한"]
        bycomp = collections.defaultdict(list)
        for P in outP: bycomp[P["comp"]].append(P)
        res["겹"][k] = {"outer 조각": len(outP), "outer 성분": len(bycomp), "info": R["info"]}
        for key, th in R["θ"].items():
            arm, pol, cap = key.split("|"); der = v0p_derived(*R["V0p 규칙"][pol]["선택"]) if arm == "V0p" else None
            fn = scores_of("V0" if arm == "V0p" else arm, R["models"].get(arm)); tot = {}
            for c_, Ps in bycomp.items():
                cc = Region(Ps, pol, fn, der).count(th["θ"]); PER[(arm, pol, cap)][c_] = cc; addc(tot, cc)
            hr_ = tot["hi"] / tot["h"]; sp_ = tot["speech"] / (tot["min"] / 60); a_, b_ = R["상한"][cap]
            res["운영점 진단"][f"{k}|{key}"] = {"θ": th["θ"], "상태": th["상태"], "유한 후보": th["유한 후보"], "feasible": th["feasible"], "cal": th["cal"], "outer U1.5": tot["sa1.5"] / tot["s"], "outer hold": hr_, "outer speech/h": sp_,
                                                "outer 상한 통과": bool(hr_ <= a_ + 1e-12 and sp_ <= b_ + 1e-9), "outer 응답": tot["fires"], "outer 성공": tot["sa1.5"]}
        fxo = collections.defaultdict(dict)
        for c_, Ps in bycomp.items(): PER[("S1", "fix", "주")][c_] = fix_count(Ps)
    for key, cm in PER.items():
        tot = {}
        for cc in cm.values(): addc(tot, cc)
        m = metr(tot); a_, b_ = (A0, B0); m["두 상한 통과(고정 주 상한)"] = bool(m["hold"] <= a_ + 1e-12 and m["speech/h"] <= b_ + 1e-9); res["합친 OOF"]["|".join(key)] = m
    comps = sorted(set().union(*[set(cm) for cm in PER.values()])); rng = np.random.default_rng(20261103); DR = [rng.choice(len(comps), len(comps)) for _ in range(1000)]
    def stat(cm, idx):
        t_ = {}
        for i in idx:
            c_ = comps[i]
            if c_ in cm: addc(t_, cm[c_])
        return None if not t_ or t_["s"] == 0 or t_["h"] == 0 else np.array([t_["sa1.5"] / t_["s"], t_["hi"] / t_["h"], t_["speech"] / (t_["min"] / 60)])
    full = np.arange(len(comps))
    for cap in ("주", "보조"):
        if ("F6p", "cont35", cap) not in PER: continue
        F = PER[("F6p", "cont35", cap)]
        for other in [a for a in ["V0", "V0p", "L2", "H6p", "D6p", "B6p", "L6p", "G1"] if (a, "cont35", cap) in PER]:
            Om = PER[(other, "cont35", cap)]; pt = stat(F, full) - stat(Om, full); B = np.array([stat(F, d) - stat(Om, d) for d in DR])
            res["차이(cont35)"][f"F6p−{other}|{cap}"] = {nm: {"점": float(pt[j]), "L": float(np.percentile(B[:, j], 2.5)), "U": float(np.percentile(B[:, j], 97.5))} for j, nm in enumerate(("U1.5", "hold", "speech/h"))}
    res["성분 수(bootstrap)"] = len(comps); res["script"] = SELF
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else (list(o) if isinstance(o, tuple) else str(o)))
    print("S32BDONE", fsha(out)); sys.exit(0)
raise SystemExit("모드?")
