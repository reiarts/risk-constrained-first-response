# -*- coding: utf-8 -*-
"""final_aux — 측정 보조(학습 없는 비교 대상 · 글 점수 기준) 최종 cal λ* · θ(71517 만 · 확인 자료 안 씀).
사용(phd-vap1-snap · /out online · /st st_run(읽기) · /k 이 스크립트 · final_assign.json · /s 산출): python3 -I final_aux.py
판(점수 · QA 는 겹별 판과 같은 코드를 옮김 · 결과를 보고 판을 고르지 않는다):
  ST 섞인 입력 m=0.35 · 0.7     /st/score_*.jsonl(bl_eval 96403d3a 의 적재 · held 무늬 · 개수 QA)
  ST 사용자 턴 m=0.35 · 0.7     /st/user/score_*.jsonl(st_user a0e17360 의 적재 · QA)
  V0g6 m=0.35                    VAP 단독 · 원 계획의 지연(B 의 m 0.7 판은 final_train.py)
  T8 m=0.35 · 0.7                글 점수 기준: 최종 fit 오프라인 pol 행 · 열 [1] · 로지스틱(fdtx_v4 fit_one "lr") — bl_eval T8 진단과 같은 학습
  FIX d 선택                     점수 상수 1 · θ 0.5 · d 후보 0.35~2.50(정수 색인 44개) 를 같은 두 상한(λ 배)으로 U 최대(동률 작은 d) · 후보 없음 = 무응답(bl_fix 의 pick 그대로)
  FIX 원형 1초                   cal 선택 없음(항상 e + max(0.35, 1.0) 뒤 첫 비보류 tick) — 동결할 값이 없어 규칙만 기록
cal 절차 = final_train.py 와 같음(실시간 cal 성분 · 공통 25반분 seed 20261110 · 50평가 · 5/50 · 분모 0 = 미판정 → 멈춤 · λ* 에서 전체 cal 로 θ(또는 d))."""
import sys, os, json, glob, pickle, time, hashlib
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
G7 = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.4"]; MAXEXC = 5; EVALS = 50
ASSIGN_SHA = "09fcac66ff39052e7b0be69271ddb6c998ad2a343958c8e4bfb643cccc5d42ef"; FDTX_SHA = "d2517fcc8b03d897204cfb9612bcc1877d54833693098a654320a29fe2edf652"
def halves(comps, seed=20261110, R=25):
    rng = np.random.default_rng(seed); cs = sorted(comps); out = []
    for _ in range(R):
        pm = rng.permutation(len(cs)); out.append(sorted(cs[i] for i in pm[: len(cs) // 2]))
    return out
def lam_star(cnt):
    ok = [float(l) for l in G7 if cnt[l] <= MAXEXC]; return max(ok) if ok else None
def den_ok(c): return c["s"] > 0 and c["h"] > 0 and c["min"] > 0
FX = "/out/fx/fdtx_v4.py"
if fsha(FX) != FDTX_SHA: raise SystemExit("FINALAUXSTOP fdtx 해시")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, A0, B0, G, POL, ext_fail = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"], F["ext_fail"]; WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
t0 = time.time(); P_ON, P_OFF, A = F["load"]()
FA = json.load(open("/k/final_assign.json", encoding="utf-8")); fin = FA["최종 배정"]
if canon(fin) != ASSIGN_SHA: raise SystemExit("FINALAUXSTOP 최종 배정 sha")
fit_s, cal_s = set(fin["fit"]), set(fin["cal"])
if fit_s & cal_s: raise SystemExit("FINALAUXSTOP 배정 중첩")
calOn = [P for P in P_ON if P["comp"] in cal_s]; comps = sorted({P["comp"] for P in calOn}); Hv = halves(comps)
QA = {}
# ── Smart Turn 점수(두 판) — 겹별 판의 적재 · QA 그대로 ──
TL = {}; nexp = 0
for l in open("/st/ticks.jsonl", encoding="utf-8"):
    r = json.loads(l); TL[(r["src"], r["piece"])] = {j: H for j, _, H in r["sil"]}; nexp += sum(1 for j, _, H in r["sil"] for h in H if not h)
def load_st(pattern, tag):
    SC = {}; nfin = 0; bad = 0; n05 = 0; files = sorted(glob.glob(pattern))
    for p in files:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l); key = (r["src"], r["piece"])
            if key in SC: raise SystemExit(f"FINALAUXSTOP {tag} 조각 중복 {key}")
            js = [j for j, _ in r["p"]]
            if len(js) != len(set(js)) or set(js) != set(TL[key]): raise SystemExit(f"FINALAUXSTOP {tag} 무음 목록 {key}")
            dd = {}
            for j, ps in r["p"]:
                H = TL[key][j]
                if len(ps) != len(H) or any((v is None) != h for v, h in zip(ps, H)): raise SystemExit(f"FINALAUXSTOP {tag} held 무늬 {key} {j}")
                for v in ps:
                    if v is None: continue
                    nfin += 1; n05 += (v == 0.5); bad += not (np.isfinite(v) and 0 <= v <= 1)
                dd[j] = np.array([np.nan if v is None else v for v in ps], float)
            SC[key] = dd
    if set(SC) != set(TL) or bad or nfin != nexp: raise SystemExit(f"FINALAUXSTOP {tag} 점수 이상 조각 {len(SC)}/{len(TL)} bad {bad} 수 {nfin}/{nexp}")
    IDX = {}
    for P in P_ON:
        for j, S in enumerate(P["sil"][POL]):
            v = SC[(P["src"], P["piece"])][j]
            if len(v) != len(S["t"]) or not np.array_equal(np.isnan(v), S["held"]): raise SystemExit(f"FINALAUXSTOP {tag} onprep 무늬")
            IDX[id(S)] = v
    QA[tag] = {"비보류 점수": nfin, "기대": nexp, "0.50000": n05, "파일 sha": {os.path.basename(p): fsha(p) for p in files}}
    return lambda S: IDX[id(S)]
fSTm = load_st("/st/score_*.jsonl", "ST 섞인 입력"); fSTu = load_st("/st/user/score_*.jsonl", "ST 사용자 턴"); QA["ticks sha"] = fsha("/st/ticks.jsonl")
def fV0(S):
    X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
# ── 글 점수 기준 T8(최종 fit 에서 학습) ──
X, y, w, g, ty = F["stack"]([P for P in P_OFF if P["comp"] in fit_s], [1], "pol")
if set(g.tolist()) - fit_s or not np.isfinite(X).all(): raise SystemExit("FINALAUXSTOP T8 학습 행")
MT8 = F["fit_one"]("lr", {}, X, y, w); os.makedirs("/s/final/models", exist_ok=True); tp = "/s/final/models/T8_lr.pkl"; pickle.dump(MT8, open(tp, "wb"), protocol=4)
QA["T8"] = {"학습 행": int(len(y)), "양성": int(y.sum()), "계수": float(MT8[1][1].coef_.ravel()[0]), "pkl sha256": fsha(tp)}
fT8 = F["cached"](F["scorer"](MT8, [1]))
fone = F["cached"](lambda S: np.ones(len(S["t"])))
DGRID = [round(0.35 + 0.05 * i, 2) for i in range(44)]; assert DGRID[0] == 0.35 and DGRID[-1] == 2.5 and len(DGRID) == 44
# ── θ 선택형 판 ──
def theta_policy(name, f, der):
    AG = OnRegion(calOn, POL, f, der).aggs(); RC = OnRegion(calOn, POL, f, der); full = {}
    for lam in G:
        b, _ = sel(AG, lam * A0, lam * B0); th = b["θ"] if b else None; c = RC.count(th)
        full[str(lam)] = {"θ": th, "cal 계수": {k: float(v) for k, v in c.items()}, "cal U1.5": c["sa1.5"] / c["s"], "cal 두 상한 통과": not ext_fail(c)}
    exc = {l: 0 for l in G7}; und = {l: 0 for l in G7}
    for h in Hv:
        hs = set(h); HA = [P for P in calOn if P["comp"] in hs]; HB = [P for P in calOn if P["comp"] not in hs]
        for Sx, Dx in ((HA, HB), (HB, HA)):
            RS_ = OnRegion(Sx, POL, f, der); AGs = RS_.aggs(); RD = OnRegion(Dx, POL, f, der); s_ok = den_ok(RS_.count(None))
            for lam in G:
                b, _ = sel(AGs, lam * A0, lam * B0); c = RD.count(b["θ"] if b else None)
                if not (s_ok and den_ok(c)): und[str(lam)] += 1; continue
                exc[str(lam)] += int(ext_fail(c))
    return finish(name, exc, und, full, "θ")
# ── d 선택형 판(FIX) — bl_fix 의 pick 과 같은 규칙 ──
def fix_policy(name, cands):
    memo = {}
    def cnt(tag, Ps, d):
        if (tag, d) not in memo: memo[(tag, d)] = OnRegion(Ps, POL, fone, v0p(1, d, WAIT)).count(0.5)
        return memo[(tag, d)]
    def none_cnt(tag, Ps):
        if (tag, None) not in memo: memo[(tag, None)] = OnRegion(Ps, POL, fone, v0p(1, 9e9, WAIT)).count(None)
        return memo[(tag, None)]
    def pick(tag, Ps, lam):
        best = None
        for d in cands:
            c = cnt(tag, Ps, d)
            if not den_ok(c): return "미판정"
            if c["hi"] / c["h"] <= lam * A0 + 1e-12 and c["speech"] / (c["min"] / 60) <= lam * B0 + 1e-9 and (best is None or c["sa1.5"] / c["s"] > best[1] + 1e-15): best = (d, c["sa1.5"] / c["s"])
        return best[0] if best else None
    full = {}
    for lam in G:
        d = pick("cal", calOn, lam)
        if d == "미판정": raise SystemExit(f"FINALAUXSTOP {name} 전체 cal 분모 0")
        c = cnt("cal", calOn, d) if d is not None else none_cnt("cal", calOn)
        full[str(lam)] = {"d": d, "cal 계수": {k: float(v) for k, v in c.items()}, "cal U1.5": c["sa1.5"] / c["s"], "cal 두 상한 통과": not ext_fail(c)}
    exc = {l: 0 for l in G7}; und = {l: 0 for l in G7}
    for i, h in enumerate(Hv):
        hs = set(h); HA = [P for P in calOn if P["comp"] in hs]; HB = [P for P in calOn if P["comp"] not in hs]
        for side, (Sx, Dx) in enumerate(((HA, HB), (HB, HA))):
            for lam in G:
                ds = pick(("S", i, side), Sx, lam)
                if ds == "미판정": und[str(lam)] += 1; continue
                c = cnt(("D", i, side), Dx, ds) if ds is not None else none_cnt(("D", i, side), Dx)
                if not den_ok(c): und[str(lam)] += 1; continue
                exc[str(lam)] += int(ext_fail(c))
    return finish(name, exc, und, full, "d")
OUT = {"script": fsha(os.path.abspath(__file__)), "fdtx": FDTX_SHA, "onprep": F["ONP"], "최종 배정 sha256": ASSIGN_SHA, "cal 성분(실시간)": comps, "반분 sha256": canon(Hv), "평가": EVALS, "QA": QA, "판": {}}
def finish(name, exc, und, full, key):
    if any(und.values()): print("FINALAUXSTOP 미판정 평가", name, und, flush=True); sys.exit(3)
    ls = lam_star(exc); OUT["판"][name] = {"초과 수": exc, "미판정 수": und, "λ*": ls, "적격": ls is not None, f"{key}*": full[f"{ls:.1f}"][key] if ls is not None else None, "전체 cal": full}
    print("FINALAUX", name, "λ*", ls, f"{key}*", OUT["판"][name][f"{key}*"], "초과", exc, flush=True)
for m in (0.35, 0.7): theta_policy(f"ST 섞인 입력 m={m}", fSTm, v0p(1, m, WAIT))
for m in (0.35, 0.7): theta_policy(f"ST 사용자 턴 m={m}", fSTu, v0p(1, m, WAIT))
theta_policy("V0g6 m=0.35", F["cached"](fV0), v0p(1, 0.35, WAIT))
for m in (0.35, 0.7): theta_policy(f"T8 m={m}", fT8, v0p(1, m, WAIT))
fix_policy("FIX d 선택(0.35~2.50 · 44후보)", DGRID)
OUT["판"]["FIX 원형 1초"] = {"규칙": "cal 선택 없음 · 항상 무음 시작 e + max(0.35, 1.0) 뒤 첫 비보류 tick 응답 · 확인에서 위험 초과를 그대로 보고(gate 없음)", "동결 값": {"d": 1.0, "θ": 0.5}}
OUT["초"] = round(time.time() - t0); json.dump(OUT, open("/s/final/aux.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("FINALAUXDONE", OUT["초"], flush=True)
