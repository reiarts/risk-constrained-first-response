# -*- coding: utf-8 -*-
"""final_l2 — 측정 보조 L2 · L2m(기존 2안) 최종 head 학습 + 최종 cal λ* · θ(71517 만).
사용(phd-vap1-snap · /work vap1 · /out online · /st = st_run(읽기) · /l2 = 실시간 채점 · /k = 이 스크립트 · l2_fold.py · final_assign.json · /s = 산출):
  python3 -I final_l2.py
레시피: 겹별 판 `l2_fold.py`(3671ed45 · /k 사본 해시 확인)를 "__lib__" 로 실행해 자료 · train_rows · fit_heads · scorer 를 **같은 코드로** 가져온다.
  학습 = 최종 fit 87성분의 실시간 조각에서 참조 사건마다 t0 + 0.3초 뒤 첫 tick 1행(보류 · 특징/글 상태 없음이면 그 사건 제외 · 다음 tick 으로 옮기지 않음) · StandardScaler + 로지스틱 C=1.
  기록: 라벨 집합이 정확히 {hold, shift} 인지(fit · cal 조각 전부) · 사건별 채택/제외 수 · 양성/음성 · fit 성분 · 수렴(n_iter < max_iter).
  cal = final_train.py 와 같은 절차(실시간 cal 성분 · 공통 25반분 seed 20261110 · 50평가 · 5/50 · 분모 0 = 미판정 → 멈춤 · 전체 cal θ).
  지연 m: 계획에 L2 의 m 이 따로 없어 겹별 판과 같이 0.35 · 0.7 둘 다 동결 값을 낸다(주 m 은 동결 때 정함 · 결과를 보고 고르지 않는다)."""
import sys, os, json, pickle, time, hashlib
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
G7 = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.4"]; MAXEXC = 5; EVALS = 50
ASSIGN_SHA = "09fcac66ff39052e7b0be69271ddb6c998ad2a343958c8e4bfb643cccc5d42ef"; L2F_SHA = "3671ed45efd2953e"
def halves(comps, seed=20261110, R=25):
    rng = np.random.default_rng(seed); cs = sorted(comps); out = []
    for _ in range(R):
        pm = rng.permutation(len(cs)); out.append(sorted(cs[i] for i in pm[: len(cs) // 2]))
    return out
def lam_star(cnt):
    ok = [float(l) for l in G7 if cnt[l] <= MAXEXC]; return max(ok) if ok else None
def den_ok(c): return c["s"] > 0 and c["h"] > 0 and c["min"] > 0
LP = "/k/l2_fold.py"
if fsha(LP)[:16] != L2F_SHA: raise SystemExit("FINALL2STOP l2_fold 해시")
t0 = time.time(); _a = sys.argv; sys.argv = ["l2_fold.py", "__lib__"]; Q = {"__name__": "l2f_lib", "__file__": LP}
try: exec(compile(open(LP, encoding="utf-8").read(), LP, "exec"), Q)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
F, P_ON, A = Q["F"], Q["P_ON"], Q["A"]; OnRegion, sel, A0, B0, G, POL, ext_fail, v0p, WAIT = Q["OnRegion"], Q["sel"], Q["A0"], Q["B0"], Q["G"], Q["POL"], Q["ext_fail"], Q["v0p"], Q["WAIT"]
FA = json.load(open("/k/final_assign.json", encoding="utf-8")); fin = FA["최종 배정"]
if canon(fin) != ASSIGN_SHA: raise SystemExit("FINALL2STOP 최종 배정 sha")
fit_s, cal_s = set(fin["fit"]), set(fin["cal"])
if fit_s & cal_s: raise SystemExit("FINALL2STOP 배정 중첩")
fitOn = [P for P in P_ON if P["comp"] in fit_s]; calOn = [P for P in P_ON if P["comp"] in cal_s]
labs = sorted({r[2] for P in fitOn + calOn for r in P["refs"]})
if labs != ["hold", "shift"]: raise SystemExit(f"FINALL2STOP 라벨 집합 {labs}")
nev = sum(len(P["refs"]) for P in fitOn)
Xf, Xm, Y, sk = Q["train_rows"](fitOn)
if len(Y) < 100 or Y.min() == Y.max(): raise SystemExit(f"FINALL2STOP 학습 행 부족 {len(Y)}")
if len(Y) + sum(sk.values()) != nev: raise SystemExit(f"FINALL2STOP 사건 수 맞지 않음 {len(Y)} + {sk} ≠ {nev}")
H = Q["fit_heads"](Xf, Xm, Y)
conv = {a: int(H[a][1].n_iter_[0]) for a in ("L2", "L2m")}
if any(v >= 3000 for v in conv.values()): raise SystemExit(f"FINALL2STOP 수렴 안 함 {conv}")
os.makedirs("/s/final/models", exist_ok=True); hp = "/s/final/models/L2_heads.pkl"; pickle.dump(H, open(hp, "wb"), protocol=4)
info = {"l2_fold": fsha(LP), "학습 성분": len({P["comp"] for P in fitOn}), "fit 참조 사건": nev, "채택 행": int(len(Y)), "제외": sk, "shift(양성)": int(Y.sum()), "hold(음성)": int((Y == 0).sum()),
        "라벨 집합": labs, "반복": conv, "L2 계수": [round(float(c), 6) for c in H["L2"][1].coef_[0]], "L2m 계수": [round(float(c), 6) for c in H["L2m"][1].coef_[0]], "head pkl sha256": fsha(hp)}
print("FINALL2HEAD", json.dumps(info, ensure_ascii=False), flush=True)
comps = sorted({P["comp"] for P in calOn}); Hv = halves(comps); OUT = {"script": fsha(os.path.abspath(__file__)), "최종 배정 sha256": ASSIGN_SHA, "head": info,
                                                                    "cal 성분(실시간)": comps, "반분 sha256": canon(Hv), "평가": EVALS, "군": {}}
for arm in ("L2", "L2m"):
    for m in (0.35, 0.7):
        f = Q["scorer"](H, arm); der = v0p(1, m, WAIT); name = f"{arm} m={m}"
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
        if any(und.values()): print("FINALL2STOP 미판정 평가", name, und, flush=True); sys.exit(3)
        ls = lam_star(exc); OUT["군"][name] = {"초과 수": exc, "미판정 수": und, "λ*": ls, "적격": ls is not None, "θ*": full[f"{ls:.1f}"]["θ"] if ls is not None else None, "전체 cal": full}
        print("FINALL2", name, "λ*", ls, "θ*", OUT["군"][name]["θ*"], "초과", exc, flush=True)
OUT["초"] = round(time.time() - t0); json.dump(OUT, open("/s/final/L2_L2m.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("FINALL2DONE", OUT["초"], flush=True)
