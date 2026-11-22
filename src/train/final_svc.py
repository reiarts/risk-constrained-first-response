# -*- coding: utf-8 -*-
"""final_svc — 서비스 민감도 기준 최종 cal λ*_s · θ_s(71517 만 · 확인 자료 안 씀).
사용(phd-vap1-snap · /out online · /k = 이 스크립트 · final_assign.json · /s = final_train 산출(모델 읽기 · 결과 쓰기)): python3 -I final_svc.py
허용선(반올림해 고정한 참조 상수): α_s = 114/16674 · β_s = 150/40.7505h(원 계수 2445.0301572916665분의 반올림 · 정확한 B 위험쌍 3.680936193…/h 로 다시 맞추지 않음).
정책: F8 · F16 · G(GBDT) · B(V0g6 m=0.7)(개발 ⑥ 점검과 같은 넷) — 모델은 final_train.py 가 저장한 /s/final/models/*.pkl(sha256 을 final_train 산출과 대조) · 같은 시간 규칙 [1, 0.7].
절차: final_train.py 와 같은 공통 25반분 · 50평가 · 각 평가 S 에서 sel(λα_s, λβ_s) → D 에서 α_s · β_s 초과 · 분모 0 = 명시적 미판정(초과로도 미초과로도 세지 않음 → 멈춤) · λ*_s = 초과 ≤ 5 인 최대 λ · 없으면 "적격 λ 없음"(보조선을 완화하지 않음).
같은 산출에 원 허용선 θ(final_train) 와 비교할 수 있게 전체 cal 계수를 함께 남긴다."""
import sys, os, json, pickle, time, hashlib
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
G7 = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.4"]; MAXEXC = 5; EVALS = 50
AS, BS = 114 / 16674, 150 / 40.7505; SVC_RAW = {"α_s": [114, 16674], "β_s": [150, 2445.0301572916665, "분 → 40.7505h 로 반올림해 고정"]}
ASSIGN_SHA = "09fcac66ff39052e7b0be69271ddb6c998ad2a343958c8e4bfb643cccc5d42ef"; FDTX_SHA = "d2517fcc8b03d897204cfb9612bcc1877d54833693098a654320a29fe2edf652"
POLS = {"E3:F8[k=1,m=0.7]": "E3_F8[k=1,m=0.7]", "E3:F16[k=1,m=0.7]": "E3_F16[k=1,m=0.7]", "E3:GBDT[k=1,m=0.7]": "E3_GBDT[k=1,m=0.7]", "V0g6 m=0.7": None}
def halves(comps, seed=20261110, R=25):
    rng = np.random.default_rng(seed); cs = sorted(comps); out = []
    for _ in range(R):
        pm = rng.permutation(len(cs)); out.append(sorted(cs[i] for i in pm[: len(cs) // 2]))
    return out
def lam_star(cnt):
    ok = [float(l) for l in G7 if cnt[l] <= MAXEXC]; return max(ok) if ok else None
def den_ok(c): return c["s"] > 0 and c["h"] > 0 and c["min"] > 0
def svc_fail(c): return bool(c["hi"] / c["h"] > AS + 1e-12 or c["speech"] / (c["min"] / 60) > BS + 1e-9)
FX = "/out/fx/fdtx_v4.py"
if fsha(FX) != FDTX_SHA: raise SystemExit("FINALSVCSTOP fdtx 해시")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, POL = F["OnRegion"], F["sel"], F["POL"]
t0 = time.time(); P_ON, _, A = F["load"]()
FA = json.load(open("/k/final_assign.json", encoding="utf-8")); fin = FA["최종 배정"]
if canon(fin) != ASSIGN_SHA: raise SystemExit("FINALSVCSTOP 최종 배정 sha")
cal_s = set(fin["cal"]); calOn = [P for P in P_ON if P["comp"] in cal_s]; comps = sorted({P["comp"] for P in calOn}); Hv = halves(comps); G = F["G"]
OUT = {"script": fsha(os.path.abspath(__file__)), "fdtx": FDTX_SHA, "최종 배정 sha256": ASSIGN_SHA, "허용선": {"α_s": AS, "β_s": BS, "원 분자 · 분모": SVC_RAW},
       "cal 성분(실시간)": comps, "반분 sha256": canon(Hv), "평가": EVALS, "정책": {}}
for name, stem in POLS.items():
    if stem is None:
        def f0(S):
            X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
        f = F["cached"](f0); src = "학습 없음"
    else:
        mp = f"/s/final/models/{stem}.pkl"; rec = json.load(open(f"/s/final/{stem}.json", encoding="utf-8"))
        if fsha(mp) != rec["학습"]["모델 pkl sha256"]: raise SystemExit(f"FINALSVCSTOP 모델 해시 {name}")
        D = pickle.load(open(mp, "rb")); f = F["cached"](F["scorer"](D["model"], D["cols"])); src = fsha(mp)
    der = F["v0p_derived"](1, 0.7, F["WAIT"][POL])
    AG = OnRegion(calOn, POL, f, der).aggs(); RC = OnRegion(calOn, POL, f, der); full = {}
    for lam in G:
        b, _ = sel(AG, lam * AS, lam * BS); th = b["θ"] if b else None; c = RC.count(th)
        full[str(lam)] = {"θ_s": th, "cal 계수": {k: float(v) for k, v in c.items()}, "cal U1.5": c["sa1.5"] / c["s"]}
    exc = {l: 0 for l in G7}; und = {l: 0 for l in G7}
    for h in Hv:
        hs = set(h); HA = [P for P in calOn if P["comp"] in hs]; HB = [P for P in calOn if P["comp"] not in hs]
        for Sx, Dx in ((HA, HB), (HB, HA)):
            RS_ = OnRegion(Sx, POL, f, der); AGs = RS_.aggs(); RD = OnRegion(Dx, POL, f, der); s_ok = den_ok(RS_.count(None))
            for lam in G:
                b, _ = sel(AGs, lam * AS, lam * BS); c = RD.count(b["θ"] if b else None)
                if not (s_ok and den_ok(c)): und[str(lam)] += 1; continue
                exc[str(lam)] += int(svc_fail(c))
    if any(und.values()): print("FINALSVCSTOP 미판정 평가", name, und, flush=True); sys.exit(3)
    ls = lam_star(exc); OUT["정책"][name] = {"모델": src, "초과 수": exc, "미판정 수": und, "λ*_s": ls, "적격": ls is not None, "θ_s*": full[f"{ls:.1f}"]["θ_s"] if ls is not None else None, "전체 cal": full}
    print("FINALSVC", name, "λ*_s", ls, "θ_s*", OUT["정책"][name]["θ_s*"], "초과", exc, flush=True)
OUT["초"] = round(time.time() - t0); json.dump(OUT, open("/s/final/svc.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("FINALSVCDONE", OUT["초"], flush=True)
