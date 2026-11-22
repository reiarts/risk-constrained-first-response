# -*- coding: utf-8 -*-
"""h2_final — 정책 채점기: (cal) 최종 head 스트림 위에서 **고정 α/β(dev 값)** 로 군마다 θ 하나를 전수 열거로 고른다 / (holdout) 고정 θ 를 holdout2 에 1회 적용해 지표·성분 bootstrap·판정.
선택·채점 로직은 이전 정책 재생 도구의 Piece(prefix-max 단계) 구현과 동일(동치 검사 통과본에서 복사) · α/β 는 **재추정하지 않고 인자로 고정**(dev: α = 127/2448 · β = 41/(5.365361111111111h)).
a17b_policy.py 본문은 글자 그대로 exec(R 은 val2/json 경로용 → Training 은 symlink 루트 /work/h2/root 사용).
채점기 기술 사항(θ·모델과 무관):
  ① 성분(pair)은 **원 metadata(meta_train.json)** 에서 전체 대상 조각에 채운다(사건 0 skip 도 포함 · raw 스트림/참조 파일의 pair 와 있으면 일치 assert) → bootstrap KeyError 경로 제거.
  ② **manifest 완전 일치**: 스트림 조각 ⊆ manifest(여분 = ROGUE → 중단) · 중복 조각 → 중단 · 원 VAP 스트림 집합 == manifest · 참조 사건 조각 ⊆ manifest · 최종 set(P) == manifest.
  ③ **모든 조각(정상 Piece 도)에 개별 wave 실길이(분) 시간표** 적용(헤더 한 번 읽어 표로) · 총합을 manifest 의 wave 실길이와 대조 · 격자 시간(a17b `min`)은 `min_grid` 로 보고만.
  ④ holdout 모드에도 **군 간 (조각 집합·shift·hold·분) 동일 assert** · cal↔holdout **세대 일치**(apply 기록의 head/T8′ sha 가 cal 과 같음) assert.
  ⑤ **원채점 계수 대조**: 원 a17b `fires` 로 발화 시각을 얻어 참조 창을 직접 순회해 hi·h·s·sa1.0/1.5/2.0·speech·fires 를 세고 Piece.count 와 일치하는지 — 경계 τ(.1/.24/.5/.9)·no-fire(None)·**선택/고정 θ** 에서 전 조각 검사(불일치 → 중단).
  ⑥ 모듈로 import 가능(합성 자가시험 `h2_final_selftest.py` 가 build·count·bootstrap 을 사건 0 skip·사건 있는 skip·일반 조각·rogue 로 시험).
cal    : python3 h2_final.py cal <R> <DI(diar json)> <REF(events)> <스트림 접두> <출력 json> <ARMS 쉼표> <manifest.json> <split 이름(calibration)> <원 VAP 스트림 jsonl> <meta json(pair)> [--alpha a --beta b]
holdout: python3 h2_final.py holdout <R> <DI> <REF> <스트림 접두> <cal 출력 json(θ)> <출력 json> <ARMS 쉼표> <manifest.json> <원 VAP 스트림 jsonl> <meta json(pair)> [--alpha a --beta b]   (확증 주 비교는 F6p − G1 · cont35 로 고정)
  - holdout 모드는 평가 자료를 **여는 단계**다: 계획 승인 뒤에만 실행 · 결과는 1회 · 기술 오류만 재시도.
"""
import sys, json, collections, pathlib, hashlib, bisect, time
import numpy as np
ALPHA = 127 / 2448; BETA = 41 / 5.365361111111111; DELTA = 10 / 533
here = pathlib.Path(__file__).parent
WAVROOT = "/work/train71517/wav"
SPLIT_KEY = {"calibration": "calibration(θ 보정 · E5 기사용)", "holdout2": "holdout2 적격(주 평가)"}
DL = (1.0, 1.5, 2.0); TAUS = [float(x) for x in np.round(np.arange(0.02, 0.99, 0.02), 2)]
POLS = ("cont35", "event", "cont10")
CHECK_TAUS = (0.1, 0.24, 0.5, 0.9)
RAW_KEYS = ("hi", "h", "s", "sa1.0", "sa1.5", "sa2.0", "speech", "fires")
def a17b_src():
    src = (here / "a17b_policy.py").read_text(encoding="utf-8"); return src, src.split('"""', 2)[2].split("res = {\"skip 조각\"")[0]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
def sha_full(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def load(R, sf, DI, REF):
    _, body = a17b_src(); sys.argv = [sys.argv[0], R, sf, DI, REF, "/dev/null", "/dev/null"]; ns = {"__name__": "a17b"}; exec(body, ns); return ns
class Piece:
    def __init__(self, ns, p, pol):
        self.p = p; self.min = p["min"]; self.min_grid = p["min"]; self.ref = p["ref"]; self.sil = []; self.pol = pol; self.ns = ns
        for sid, e, tt, ss in ns["cands"](p, pol):
            if len(tt) == 0: continue
            vals, times = [], []; cur = -np.inf
            for v, t in zip(np.nan_to_num(np.asarray(ss, float), nan=-1.0), tt):
                if v > cur: cur = v; vals.append(float(v)); times.append(float(t))
            self.sil.append((vals, times))
        self.cache = {}
        for vals, times in self.sil:
            for x in times:
                if x in self.cache: continue
                cls = ns["classify"](p, x); ri = None
                for i, (t0, g, lab) in enumerate(self.ref):
                    if t0 <= x < t0 + g: ri = i; break
                self.cache[x] = (cls == "참조 발화 중", ri)
        self.nh = sum(1 for *_, lab in self.ref if lab == "hold"); self.ns_ = len(self.ref) - self.nh
    def fires(self, tau):
        if tau is None: return []
        out = []
        for vals, times in self.sil:
            k = bisect.bisect_left(vals, tau)
            if k < len(vals): out.append(times[k])
        return out
    def count(self, tau):
        ft = self.fires(tau); c = collections.Counter(); c["min"] = self.min; c["min_avail"] = self.min; c["min_grid"] = self.min_grid; c["fires"] = len(ft); c["h"] = self.nh; c["s"] = self.ns_
        best = {}; hit = set()
        for x in ft:
            sp, ri = self.cache[x]; c["speech"] += sp
            if ri is None: continue
            t0, g, lab = self.ref[ri]
            if lab == "hold": hit.add(ri)
            else: best[ri] = min(best.get(ri, np.inf), x - t0)
        c["hi"] = len(hit)
        for d in DL: c[f"sa{d}"] = sum(1 for v in best.values() if v < d)
        return c
class NullPiece:
    """예정된 skip 조각(분리 화자 < 2 · 정책이 한 번도 응답할 수 없음) — 참조 사건은 분모에 남기고 응답 0 · 시간은 wave 실길이(분) 로 전체 노출 시간에 포함(주 분모) · 스트림 가용 시간은 0(조건부 보조)."""
    def __init__(self, refs, minutes): self.ref = refs; self.nh = sum(1 for *_, lab in refs if lab == "hold"); self.ns_ = len(refs) - self.nh; self.min = float(minutes); self.min_grid = 0.0; self.sil = []
    def fires(self, tau): return []
    def count(self, tau):
        c = collections.Counter(); c["min"] = self.min; c["min_avail"] = 0.0; c["min_grid"] = 0.0; c["fires"] = 0; c["h"] = self.nh; c["s"] = self.ns_; c["hi"] = 0; c["speech"] = 0
        for d in DL: c[f"sa{d}"] = 0
        return c
def agg(pp, sel=None):
    c = collections.Counter()
    for k in (sel if sel is not None else pp): c.update(pp[k])
    return c
def metrics(c):
    hrs = c["min"] / 60; hrs_av = c.get("min_avail", c["min"]) / 60; m = {"hold": (c["hi"] / c["h"]) if c["h"] else float("nan")}
    for d in DL: m[f"U{d}"] = (c[f"sa{d}"] / c["s"]) if c["s"] else float("nan")
    m["speech/h"] = c["speech"] / max(1e-9, hrs); m["speech/h(가용시간 조건부)"] = c["speech"] / max(1e-9, hrs_av); m["fires/h"] = c["fires"] / max(1e-9, hrs); return m
def wave_table(files, wavroot=None):
    """조각별 wave 실길이(분) 표 — 헤더 한 번씩 읽음."""
    import soundfile as sf
    out = {}
    for f in files:
        i = sf.info(f"{wavroot or WAVROOT}/{f}.wav"); out[f] = i.frames / i.samplerate / 60.0
    return out
def build(ns, split, pol, REF, MAN, DIAR, stream_path, META, wave_tab=None, wavroot=None):
    """manifest 의 split 전체 조각을 열거: 스트림 있는 조각 = Piece · 예정 skip(원 VAP 스트림 skip 표시 ∧ 분리 화자 < 2) = NullPiece · 그 밖의 누락 = 중단. 여분(ROGUE)·중복·원 스트림/참조 집합 불일치도 중단. 모든 조각 시간 = wave 실길이(분). pair 는 META 에서."""
    man = json.load(open(MAN, encoding="utf-8")); allf = man[SPLIT_KEY[split]]["files"]; allset = set(allf)
    if len(allset) != len(allf): raise SystemExit(f"MANIFEST_DUP {len(allf) - len(allset)}")
    names = [p["piece"] for p in ns["pieces"] if p["split"] == split]
    dup = [k for k, v in collections.Counter(names).items() if v > 1]
    if dup: raise SystemExit(f"STREAM_DUP {len(dup)} {dup[:5]}")
    rogue = sorted(set(names) - allset)
    if rogue: raise SystemExit(f"ROGUE_PIECE {len(rogue)} {rogue[:5]}")
    P = {p["piece"]: Piece(ns, p, pol) for p in ns["pieces"] if p["split"] == split}
    wave = {}
    for l in open(stream_path, encoding="utf-8"):
        s_ = json.loads(l); wave[s_["piece"]] = ("skip", s_["skip"]) if "skip" in s_ else ("ok", None)
    if set(wave) != allset: raise SystemExit(f"ORIG_STREAM_SET_MISMATCH extra={len(set(wave) - allset)} missing={len(allset - set(wave))} {sorted(set(wave) ^ allset)[:5]}")
    D = json.load(open(DIAR))["full"]
    refs = collections.defaultdict(list); refpair = {}
    for l in open(REF, encoding="utf-8"):
        e = json.loads(l)
        if e.get("split") == split: refs[e["piece"]].append((e["t"], e["gap"], e["label"])); refpair[e["piece"]] = e["pair"]
    if set(refs) - allset: raise SystemExit(f"REF_OUTSIDE_MANIFEST {len(set(refs) - allset)}")
    meta = json.load(open(META, encoding="utf-8"))
    miss_meta = [f for f in allf if f not in meta]
    if miss_meta: raise SystemExit(f"META_MISSING {len(miss_meta)} {miss_meta[:5]}")
    pair = {f: meta[f]["pair"] for f in allf}
    bad_split = [f for f in allf if meta[f].get("split") != split]
    if bad_split: raise SystemExit(f"META_SPLIT_MISMATCH {len(bad_split)} {bad_split[:5]}")
    bad_pair = [f for f in refpair if refpair[f] != pair[f]]
    if bad_pair: raise SystemExit(f"PAIR_MISMATCH(ref↔meta) {len(bad_pair)} {bad_pair[:5]}")
    if wave_tab is None: wave_tab = wave_table(allf, wavroot)
    skip, unexpected = {}, []
    for f in allf:
        if f in P:
            P[f].min = wave_tab[f]; continue
        st = wave.get(f); nspk = len({x[2] for x in D.get(f, [])})
        if st and st[0] == "skip" and nspk < 2:
            P[f] = NullPiece(refs.get(f, []), wave_tab[f]); skip[f] = {"이유": st[1], "분리 화자 수": nspk, "분": round(wave_tab[f], 3), "사건": len(refs.get(f, []))}
        else: unexpected.append({"file": f, "stream": st, "분리 화자 수": nspk})
    if unexpected: raise SystemExit(f"UNEXPECTED_MISSING {len(unexpected)} {unexpected[:5]}")
    assert set(P) == allset, "set(P) ≠ manifest"
    for f in P: assert len(P[f].ref) == len(refs.get(f, [])), ("참조 사건 수 불일치", f)
    tot_min = sum(wave_tab[f] for f in allf); man_h = man[SPLIT_KEY[split]].get("wave 실길이h")
    if man_h is not None and abs(tot_min / 60 - man_h) > 0.01: raise SystemExit(f"WAVE_TOTAL_MISMATCH {tot_min / 60:.4f}h vs manifest {man_h}h")
    info = {"manifest 조각": len(allf), "스트림 조각": sum(1 for v in P.values() if isinstance(v, Piece)), "예정 skip 조각": len(skip), "skip 사건": sum(v["사건"] for v in skip.values()), "skip shift": sum(1 for f in skip for *_, lab in refs.get(f, []) if lab == "shift"), "skip 분 합": round(sum(v["분"] for v in skip.values()), 2),
            "분 합(wave)": round(tot_min, 3), "분 합(격자 · 보고만)": round(sum(v.min_grid for v in P.values()), 3), "manifest wave h": man_h, "skip 목록": skip, "pair": pair}
    return P, info
def equiv_check(ns, P, pol):
    bad = 0; n = 0
    for tau in CHECK_TAUS:
        for k, pc in P.items():
            a = sorted(f[2] for f in ns["fires"](pc.p, pol, tau, ns["CAND"][pol][k])); b = sorted(pc.fires(tau)); n += 1
            if len(a) != len(b) or any(abs(x - y) > 1e-9 for x, y in zip(a, b)): bad += 1
    return bad, n
def raw_count(ns, pc, pol, tau):
    """원채점: 원 a17b fires 로 발화 시각 → 참조 창을 직접 순회. Piece 의 prefix-max·cache 를 쓰지 않는다."""
    c = collections.Counter()
    if isinstance(pc, NullPiece): ft = []
    else: ft = [] if tau is None else [f[2] for f in ns["fires"](pc.p, pol, tau, ns["CAND"][pol][pc.p["piece"]])]
    c["fires"] = len(ft)
    for x in ft: c["speech"] += (ns["classify"](pc.p, x) == "참조 발화 중")
    for t0, g, lab in pc.ref:
        inside = [x for x in ft if t0 <= x < t0 + g]
        if lab == "hold": c["h"] += 1; c["hi"] += len(inside) > 0
        else:
            c["s"] += 1
            if inside:
                for d in DL: c[f"sa{d}"] += (min(inside) - t0) < d
    return c
def raw_check(ns, P, pol, taus):
    """선택/고정 θ 를 포함한 τ 들에서 전 조각 Piece.count ↔ raw_count 계수 일치(RAW_KEYS)."""
    bad = []; n = 0
    for tau in taus:
        for k, pc in P.items():
            a = pc.count(tau); b = raw_count(ns, pc, pol, tau); n += 1
            if any(int(a[key]) != int(b[key]) for key in RAW_KEYS): bad.append((k, tau, {key: (int(a[key]), int(b[key])) for key in RAW_KEYS if int(a[key]) != int(b[key])}))
    return bad, n
def select(P, cands):
    best = None; n_ok = 0
    for tau in cands:
        c = agg({k: pc.count(tau) for k, pc in P.items()}); hr = c["hi"] / c["h"]; sph = c["speech"] / max(1e-9, c["min"] / 60); U = c["sa1.5"] / c["s"]
        ok = hr <= ALPHA + 1e-12 and sph <= BETA + 1e-9; n_ok += ok
        if ok and (best is None or U > best["U"] + 1e-15): best = {"θ": tau, "U": U, "hold": hr, "speech/h": sph, "raw": {k: int(c[k]) for k in ("hi", "h", "sa1.5", "sa1.0", "s", "speech", "fires")}, "min": c["min"], "min_avail": c["min_avail"]}
    return best, n_ok
def cand_full(P): return sorted({v for pc in P.values() for vals, _ in pc.sil for v in vals if v > -0.5}) + [None]
def boot_diff(PP, pair, a, b, pol, seed=20261103, n_boot=1000):
    """성분(pair) bootstrap — 전체 대상 조각이 pair 에 있어야 한다(없으면 중단)."""
    A, B = PP[(a, pol)], PP[(b, pol)]; ids = sorted(A); assert set(ids) == set(B), "두 군 조각 집합 다름"
    miss = [i for i in ids if i not in pair]
    if miss: raise SystemExit(f"PAIR_MISSING {len(miss)} {miss[:5]}")
    prs = sorted({pair[i] for i in ids}); byp = collections.defaultdict(list)
    for i in ids: byp[pair[i]].append(i)
    r = np.random.default_rng(seed); draws = [[i for p in r.choice(prs, len(prs)) for i in byp[p]] for _ in range(n_boot)]
    full = {k: metrics(agg(A))[k] - metrics(agg(B))[k] for k in ("U1.5", "U1.0", "hold", "speech/h")}
    dd = collections.defaultdict(list)
    for sel in draws:
        ma, mb = metrics(agg(A, sel)), metrics(agg(B, sel))
        for k in full: dd[k].append(ma[k] - mb[k])
    for k in dd: dd[k] = np.array(dd[k], dtype=float)
    return {k: {"점": full[k], "L": float(np.nanpercentile(v, 2.5)), "U": float(np.nanpercentile(v, 97.5)), "nan 복제": int(np.isnan(v).sum())} for k, v in dd.items()}, len(prs)
def read_verdict(d):
    L, Uu = d["U1.5"]["L"], d["U1.5"]["U"]
    return ("NI 충족(L > −δ)" if L > -DELTA else "NI 미확인(L ≤ −δ)") + " · " + ("우월 관측(L > 0)" if L > 0 else ("열세 관측(U < 0)" if Uu < 0 else "우월 미확인(0 포함)"))
def _np(o):
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    raise TypeError(str(type(o)))
def apply_record(IN):
    p = pathlib.Path(f"{IN}_apply.json")
    if not p.exists(): raise SystemExit(f"APPLY_RECORD_MISSING {p}")
    a = json.load(open(p, encoding="utf-8")); return {"heads sha256": a["heads sha256"], "T8′ sha256": a["T8′ sha256"], "feat sha256": a.get("feat sha256")}
def set_sig(P):
    tot = agg({k: pc.count(None) for k, pc in P.items()}); return (tuple(sorted(P)), int(tot["s"]), int(tot["h"]), round(tot["min"], 4))
def main():
    global ALPHA, BETA
    MODE = sys.argv[1]; args = sys.argv[2:]
    if "--alpha" in args: ALPHA = float(args[args.index("--alpha") + 1])
    if "--beta" in args: BETA = float(args[args.index("--beta") + 1])
    args = [a for i, a in enumerate(args) if not (a.startswith("--") or (i > 0 and args[i - 1].startswith("--")))]
    src, _ = a17b_src()
    if MODE == "cal":
        R, DI, REF, IN, OUT, ARMS_S, MAN, SPLIT, ORIG, META = args[:10]; ARMS = ARMS_S.split(",")
        gen = apply_record(IN)
        res = {"log": {"α": ALPHA, "β": BETA, "δ": DELTA, "split": SPLIT, "a17b 해시": hashlib.sha256(src.encode()).hexdigest()[:16], "스트림 해시": {a: sha(f"{IN}_{a}_oof.jsonl") for a in ARMS}, "DI": sha(DI), "REF": sha(REF), "manifest": sha(MAN), "원 스트림": sha(ORIG), "meta": sha(META), "세대(apply 기록)": gen, "실행 인자": args,
                       "분모 계약": "전체 적격 집합 · 모든 조각 wave 실길이 · 예정 skip 은 NullPiece(사건 유지 · 응답 0) · 조건부 speech/h 는 보조"}, "동치 검사": {}, "원채점 대조": {}, "선택": {}, "집합": {}}
        man_files = json.load(open(MAN, encoding="utf-8"))[SPLIT_KEY[SPLIT]]["files"]; wt = wave_table(man_files); sets = {}
        for a in ARMS:
            ns = load(R, f"{IN}_{a}_oof.jsonl", DI, REF)
            for pol in POLS:
                P, miss = build(ns, SPLIT, pol, REF, MAN, DI, ORIG, META, wt); Pq = {k: v for k, v in P.items() if isinstance(v, Piece)}; bad, n = equiv_check(ns, Pq, pol)
                res["동치 검사"][f"{a}·{pol}"] = {"불일치": bad, "검사 수": n, "조각(스트림)": len(Pq), "예정 skip": {k: v for k, v in miss.items() if k not in ("skip 목록", "pair")}}
                sets[(a, pol)] = set_sig(P); tot = agg({k: pc.count(None) for k, pc in P.items()}); res["집합"][f"{a}·{pol}"] = {"조각": len(P), "shift": int(tot["s"]), "hold": int(tot["h"]), "분(전체 wave)": round(tot["min"], 2), "분(스트림 가용)": round(tot["min_avail"], 2), "분(격자 · 보고만)": round(tot["min_grid"], 2)}
                if a == ARMS[0] and pol == "cont35": res["log"]["skip 목록"] = miss["skip 목록"]; res["log"]["성분 수"] = len(set(miss["pair"].values()))
                if bad: json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_np); print("EQUIV_FAIL", a, pol); sys.exit(2)
                b, n_ok = select(P, cand_full(Pq)); res["선택"][f"{a}·{pol}"] = {"후보 수": len(cand_full(Pq)), "feasible 수": n_ok, **(b if b else {"θ": None, "U": 0.0, "비고": "feasible 없음 → no-fire(0결정 정책)"})}
                rb, rn = raw_check(ns, P, pol, list(CHECK_TAUS) + [None, (b["θ"] if b else None)]); res["원채점 대조"][f"{a}·{pol}"] = {"불일치": len(rb), "검사 수": rn, "τ": list(CHECK_TAUS) + ["no-fire", "θ(선택)"], "예": rb[:3]}
                if rb: json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_np); print("RAWCOUNT_FAIL", a, pol, rb[:3]); sys.exit(3)
        for pol in POLS:
            assert len({sets[(a, pol)] for a in ARMS}) == 1, ("군 간 조각·분모 불일치", pol, {a: sets[(a, pol)][1:] for a in ARMS})
        res["log"]["script sha256"] = sha_full(__file__)
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_np)
        print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False, indent=1, default=_np)); print("H2CALDONE", flush=True)
    elif MODE == "holdout":
        R, DI, REF, IN, CALJ, OUT, ARMS_S, MAN, ORIG, META = args[:10]; ARMS = ARMS_S.split(","); MAIN = ("F6p", "G1")  # 확증 비교 고정(임의 승격 방지)
        cal = json.load(open(CALJ, encoding="utf-8")); gen = apply_record(IN)
        assert abs(cal["log"]["α"] - ALPHA) < 1e-12 and abs(cal["log"]["β"] - BETA) < 1e-9 and cal["log"].get("δ", DELTA) == DELTA, "cal json 의 α/β/δ 와 실행 인자가 다름"
        assert set(cal["log"]["스트림 해시"]) >= set(ARMS), "cal 에 없는 군"
        cg = cal["log"].get("세대(apply 기록)"); assert cg and cg["heads sha256"] == gen["heads sha256"] and cg["T8′ sha256"] == gen["T8′ sha256"], ("cal↔holdout 세대 불일치", cg, gen)
        assert cal["log"].get("script sha256") == sha_full(__file__), "cal 을 만든 채점기와 지금 채점기가 다름"
        res = {"log": {"α": ALPHA, "β": BETA, "δ": DELTA, "cal json 해시": sha(CALJ), "스트림 해시": {a: sha(f"{IN}_{a}_oof.jsonl") for a in ARMS}, "DI": sha(DI), "REF": sha(REF), "manifest": sha(MAN), "원 스트림": sha(ORIG), "meta": sha(META), "세대(apply 기록)": gen, "실행 인자": args, "θ(cal 고정)": {}}, "동치 검사": {}, "원채점 대조": {}, "집합": {}, "결과": {}, "차이 [95%]": {}, "판정 요약": {}}
        man_files = json.load(open(MAN, encoding="utf-8"))[SPLIT_KEY["holdout2"]]["files"]; wt = wave_table(man_files); sets = {}; PP = {}; pair = None
        for a in ARMS:
            ns = load(R, f"{IN}_{a}_oof.jsonl", DI, REF)
            for pol in POLS:
                th = cal["선택"][f"{a}·{pol}"]["θ"]; res["log"]["θ(cal 고정)"][f"{a}·{pol}"] = th
                P, miss = build(ns, "holdout2", pol, REF, MAN, DI, ORIG, META, wt); Pq = {k: v for k, v in P.items() if isinstance(v, Piece)}; bad, n = equiv_check(ns, Pq, pol)
                res["동치 검사"][f"{a}·{pol}"] = {"불일치": bad, "검사 수": n, "조각(스트림)": len(Pq), "예정 skip": {k: v for k, v in miss.items() if k not in ("skip 목록", "pair")}}
                if pair is None: pair = miss["pair"]
                assert miss["pair"] == pair, "군/정책 간 pair 표 불일치"
                sets[(a, pol)] = set_sig(P); tot = agg({k: pc.count(None) for k, pc in P.items()}); res["집합"][f"{a}·{pol}"] = {"조각": len(P), "shift": int(tot["s"]), "hold": int(tot["h"]), "분(전체 wave)": round(tot["min"], 2), "분(스트림 가용)": round(tot["min_avail"], 2), "분(격자 · 보고만)": round(tot["min_grid"], 2), "성분": len(set(pair.values()))}
                if a == ARMS[0] and pol == "cont35": res["log"]["skip 목록"] = miss["skip 목록"]
                if bad: json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_np); print("EQUIV_FAIL", a, pol); sys.exit(2)
                rb, rn = raw_check(ns, P, pol, list(CHECK_TAUS) + [None, th]); res["원채점 대조"][f"{a}·{pol}"] = {"불일치": len(rb), "검사 수": rn, "τ": list(CHECK_TAUS) + ["no-fire", "θ(고정)"], "예": rb[:3]}
                if rb: json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_np); print("RAWCOUNT_FAIL", a, pol, rb[:3]); sys.exit(3)
                PP[(a, pol)] = {k: pc.count(th) for k, pc in P.items()}; c = agg(PP[(a, pol)]); m = metrics(c)
                res["결과"][f"{a}·{pol}"] = {"θ": th, **{k: round(v, 5) for k, v in m.items()}, "raw": {k: int(c[k]) for k in ("hi", "h", "sa1.5", "sa1.0", "s", "speech", "fires")}, "min": c["min"], "min_avail": c["min_avail"], "상한(dev 고정값)": {"hold≤α": m["hold"] <= ALPHA + 1e-12, "speech≤β": m["speech/h"] <= BETA + 1e-9}}
        for pol in POLS:
            assert len({sets[(a, pol)] for a in ARMS}) == 1, ("군 간 조각·분모 불일치", pol, {a: sets[(a, pol)][1:] for a in ARMS})
        # raw 스트림의 pair 와 META pair 가 있으면 같아야 한다
        for l in open(f"{IN}_G0a_raw.jsonl", encoding="utf-8"):
            e = json.loads(l)
            if e["piece"] in pair: assert e["pair"] == pair[e["piece"]], ("PAIR_MISMATCH(raw↔meta)", e["piece"])
        pairs = [MAIN] + [p for p in (("F6p", "L6p"), ("M1r", "G1"), ("F6p", "M1r")) if p != MAIN and p[0] in ARMS and p[1] in ARMS]
        for pol in POLS:
            for a, b in pairs: res["차이 [95%]"][f"{a} − {b} · {pol}"], npr = boot_diff(PP, pair, a, b, pol); res["차이 [95%]"][f"{a} − {b} · {pol}"]["성분 수"] = npr
        for a, b in pairs:
            k = f"{a} − {b} · cont35"; res["판정 요약"][k] = {"ΔU1.5": res["차이 [95%]"][k]["U1.5"], "판정": read_verdict(res["차이 [95%]"][k]), "주/보조": "확증(주)" if (a, b) == MAIN else "보조", "성분 수": res["차이 [95%]"][k]["성분 수"]}
        res["log"]["script sha256"] = sha_full(__file__); res["log"]["개봉 시각"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_np)
        print(json.dumps({k: res[k] for k in ("log", "동치 검사", "원채점 대조", "집합", "결과", "판정 요약")}, ensure_ascii=False, indent=1, default=_np)); print("H2HOLDOUTDONE", flush=True)
    else: raise SystemExit(f"unknown mode {MODE}")
if __name__ == "__main__": main()
