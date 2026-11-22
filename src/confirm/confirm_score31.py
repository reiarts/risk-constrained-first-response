# -*- coding: utf-8 -*-
"""confirm_score31 — 71631 전이 측정의 재보정 θ 동결(recal) · 계수(count).
정책: F · G · B(71517 최종 모형 · 시간 규칙 그대로 · frozen/policies.json · 모형 pkl sha 대조). 예산 = 원 α · β.
recal <fdtx> <policies> <모형 폴더> <onprep31 pkl(탐색)> <출력 json>
  71631 **탐색** 주 판에서 최종 cal 과 같은 25반분 λ* 절차(final_aux.py `theta_policy` · halves seed 20261110 · R 25 · 초과 ≤ 5/50)로
  정책별 λ* · θ 를 고른다(제2 해석 · 확인 전에 동결). 적격 λ 가 없으면 θ = None(무응답 · 원 θ 해석을 대체하지 않음).
  반분 평가 미판정이 하나라도 있거나 전체 탐색 분모가 0 이면 선택 전에 멈춘다(원 final_aux.finish 와 같은 경계).
  동결한 frozen/recal_71631.json(4a4c1906)은 이 보강 전 판(0ea95a5f)으로 만들었고 F · G · B 전 λ 미판정 0 이라 선택 결과가 같다(별도 검산) — 원 기록 그대로 둔다.
count <fdtx> <policies> <모형 폴더> <onprep31 pkl> <recal json> <dataset> <출력 폴더>
  판 3 × 해석 2(제1 = 원 θ 옮김 · 제2 = 탐색 재보정 θ)마다 엄격 계수표(r1-confirm-counts-1 · 두 통계 구현의 입력과 같은 형식)와
  meta(창 안 응답 수 fires_window · 판 · 해석 · θ · λ)를 쓴다. 성분 = onprep31 의 inventory 성분.
  dataset 칸 = 정확한 자료 ID(DS31 중 하나) · 판 · 해석은 counts31_index.json 의 파일명 · 판 · 해석 · sha 로만 결속."""
import sys, os, json, pickle, hashlib
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("SCORE31STOP", m, flush=True); sys.exit(2)
MODE = sys.argv[1]; FXP, POLF, MD, ONP = sys.argv[2:6]
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FXP}
try: exec(compile(open(FXP, encoding="utf-8").read(), FXP, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, A0, B0, GRID, POL, ext_fail = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"], F["ext_fail"]; WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
REG = {p["키"]: p for p in json.load(open(POLF, encoding="utf-8"))["정책"]}
K9 = ("s", "sa1.0", "sa1.5", "sa2.0", "h", "hi", "speech", "min", "fires")
def fV0(S):
    X = S["X"]; ok = np.isfinite(X).all(1); o = np.full(len(X), np.nan); o[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return o
def policy(key):
    p = REG[key]
    if p["점수"] == "model":
        pp = f"{MD}/{p['모형 pkl']}"
        if fsha(pp) != p["모형 pkl sha256"]: stop(f"모형 pkl 해시 {key}")
        D = pickle.load(open(pp, "rb")); return F["cached"](F["scorer"](D["model"], D["cols"])), F["make_der"](D["rule"])
    if p["점수"] == "v0": return F["cached"](fV0), v0p(1, p["시간 규칙"]["m"], WAIT)
    stop(f"지원 밖 정책 {key}")
X = pickle.load(open(ONP, "rb")); VER = X["판"]; MAIN = [k for k in VER if k.startswith("주")][0]
def den_ok(c): return c["s"] > 0 and c["h"] > 0 and c["min"] > 0
def halves(comps, seed=20261110, R=25):
    rng = np.random.default_rng(seed); cs = sorted(comps); out = []
    for _ in range(R):
        pm = rng.permutation(len(cs)); out.append(sorted(cs[i] for i in pm[: len(cs) // 2]))
    return out
G7 = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.4"]
DS31 = ("71631", "71631-explore-rehearsal")                            # 계수표 dataset = 정확한 자료 ID 하나(판 · 해석은 index 로만 결속)
def lam_select(key, exc, und):
    """원 final_aux.finish 와 같이 반분 평가에 미판정이 하나라도 있으면 선택 전에 멈춘다(50평가에서 미판정을 빼고 통과율을 다시 정의하지 않음)."""
    if any(und.values()): stop(f"재보정 미판정 평가 {key} {und}")
    ok = [float(l) for l in G7 if exc[l] <= 5]; return max(ok) if ok else None
if MODE == "recal":
    OUT = sys.argv[6]
    if os.path.exists(OUT): stop("출력이 이미 있음")
    Ps = VER[MAIN]; comps = sorted({P["comp"] for P in Ps}); Hv = halves(comps); res = {"script": fsha(os.path.abspath(__file__)), "onprep31": fsha(ONP), "판": MAIN, "성분": comps,
                                                                                   "반분 sha256": hashlib.sha256(json.dumps(Hv, ensure_ascii=False).encode("utf-8")).hexdigest(), "정책": {}}
    for key in ("F", "G", "B"):
        f, der = policy(key); AG = OnRegion(Ps, POL, f, der).aggs(); RC = OnRegion(Ps, POL, f, der); full = {}
        for lam in GRID:
            b, _ = sel(AG, lam * A0, lam * B0); th = b["θ"] if b else None; c = RC.count(th)
            if not den_ok(c): stop(f"재보정 전체 탐색 분모 0 {key} λ {lam}")
            full[str(lam)] ={"θ": th, "탐색 U1.5": c["sa1.5"] / c["s"], "탐색 두 상한 통과": not ext_fail(c)}
        exc = {l: 0 for l in G7}; und = {l: 0 for l in G7}
        for h in Hv:
            hs = set(h); HA = [P for P in Ps if P["comp"] in hs]; HB = [P for P in Ps if P["comp"] not in hs]
            for Sx, Dx in ((HA, HB), (HB, HA)):
                RS_ = OnRegion(Sx, POL, f, der); AGs = RS_.aggs(); RD = OnRegion(Dx, POL, f, der); s_ok = den_ok(RS_.count(None))
                for lam in GRID:
                    b, _ = sel(AGs, lam * A0, lam * B0); c = RD.count(b["θ"] if b else None)
                    if not (s_ok and den_ok(c)): und[str(lam)] += 1; continue
                    exc[str(lam)] += int(ext_fail(c))
        ls = lam_select(key, exc, und)
        res["정책"][key] = {"λ*": ls, "θ": full[f"{ls:.1f}"]["θ"] if ls is not None else None, "초과 수": exc, "미판정 수": und, "전체 탐색": full, "원 θ(71517 최종 cal)": REG[key]["θ"]}
        print("RECAL31", key, "λ*", ls, "θ", res["정책"][key]["θ"], flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("RECAL31DONE", fsha(OUT)[:16], flush=True)
elif MODE == "count":
    RECAL, DSET, OD = sys.argv[6:9]; RC_ = json.load(open(RECAL, encoding="utf-8"))
    if DSET not in DS31: stop(f"자료 ID {DSET!r} — 전이 계수표는 {DS31} 만")
    if os.path.exists(OD) and os.listdir(OD): stop("출력 폴더가 비어 있지 않음")
    os.makedirs(OD, exist_ok=True); FN = {}; idx = []
    for vi, (vname, Ps) in enumerate(VER.items()):
        comps = sorted({P["comp"] for P in Ps})
        for ri, (rname, thf, lamf) in enumerate((("제1 판독: 원 θ 옮김", lambda k: REG[k]["θ"], lambda k: REG[k]["λ*"]), ("제2 판독: 71631 탐색 재보정 θ", lambda k: RC_["정책"][k]["θ"], lambda k: RC_["정책"][k]["λ*"]))):
            pol = {}; meta = {}
            for key in ("F", "G", "B"):
                f, der = policy(key); th = thf(key); per = {}; fw = 0
                for c in comps:
                    sub = [P for P in Ps if P["comp"] == c]; R = OnRegion(sub, POL, f, der); cc = R.count(th)
                    per[c] = {k: (float(cc[k]) if k == "min" else int(cc[k])) for k in K9}
                    if th is not None and len(R.SS):                          # 창 안 응답 수(71631): 첫 응답 tick 이 그 조각의 유효 창 안
                        cnt = np.add.reduceat((R.AV < th).astype(np.int64), R.SS); fired = cnt < R.SL; tk = R.AT[R.SS[fired] + cnt[fired]]
                        T = np.concatenate([S["t"] for P in sub for S in P["sil"][POL] if len(S["t"])]) if sub else np.zeros(0)
                        W = np.concatenate([np.full(len(S["t"]), i) for i, P in enumerate(sub) for S in P["sil"][POL] if len(S["t"])]) if sub else np.zeros(0, int)
                        fw += int(sum(sub[int(W[q])]["창"][0] <= T[q] < sub[int(W[q])]["창"][1] for q in tk))
                pol[key] = {"role": REG[key]["역할"], "lambda": lamf(key), "theta": th, "counts": per}
                meta[key] = {"창 안 응답 수": fw, "응답(창 밖 포함)": sum(v["fires"] for v in per.values())}
            out = {"schema": "r1-confirm-counts-1", "dataset": DSET, "components": comps, "policies": pol,
                   "constants": {"alpha": "127/2448", "beta": "41/5.365361111111111", "delta": 0.016241, "B": 10000, "seed": 20261110}}
            fn = f"counts31_v{vi}_r{ri + 1}.json"; json.dump(out, open(f"{OD}/{fn}", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            idx.append({"파일": fn, "판": vname, "판독": rname, "sha256": fsha(f"{OD}/{fn}"), "정책 meta": meta,
                        "합계": {k: {kk: sum(v[kk] for v in pol[k]["counts"].values()) for kk in K9} for k in pol}})
    json.dump({"script": fsha(os.path.abspath(__file__)), "onprep31": fsha(ONP), "recal": fsha(RECAL), "계수표": idx}, open(f"{OD}/counts31_index.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SCORE31DONE", json.dumps([[r["판"][:8], r["판독"][:6], {k: v["sa1.5"] for k, v in r["합계"].items()}] for r in idx], ensure_ascii=False), flush=True)
else: stop("모드?")
