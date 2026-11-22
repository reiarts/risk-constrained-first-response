# -*- coding: utf-8 -*-
"""final_h3 — H3 ① · ② 의 동결 모형 만들기(71517 개발 자료만 · 확인 자료 미사용).
① 대리(surrogate): 최종 G(GBDT · 최종 pkl 10ac155a)의 **최종 fit 행 logit** 을 회귀 목표로 잎 8개 CART 회귀 트리(DecisionTreeRegressor · max_leaf_nodes 8 ·
   min_samples_leaf 20 · random_state 20261110 · 개발 진단과 같은 설정)를 학습. 대리 점수 = round(σ(대리 logit), 5)(scorer 와 같은 5자리) · 시간 규칙 = G 와 같은 [1, 0.7].
   θ 변환(cal 에서만): 실시간 cal 성분 tick(**보류 제외 · 유한 · 가중 없음** = 등록 문면)에서 q = 비율(G 점수 ≥ θ_G) ·
   θ_sur = quantile(대리 점수, 1 − q, linear) · 비교는 ≥ · θ_G 가 없으면 대리도 없음. 시간 규칙 적용 뒤 모집단 값은 진단으로 함께 기록한다.
   첫 판은 시간 규칙 뒤 모집단을 썼고, 정정은 h3_meta_fix.py 로 메타만 바꿨다(두 모집단 θ_sur = 0.41475 같음 · 트리 · θ 불변).
② 안정성: F8 · GBDT 의 개발 5겹 모형을 1차 기록(`/out/fdtx/runs/<정책>.pkl`)의 겹별 cfg · 규칙으로 다시 학습(w71631_eval 과 같은 절차 · 가중 · refit 반영)하고
   cal 전체 λ 7개 θ 가 기록과 같은지 확인(다르면 멈춤) · 겹 θ = 그 겹의 50평가 λ*(`/lam/<정책>__k<k>.json`)의 기록 θ. 최종 모형은 최종 pkl 과 θ*.
사용(phd-vap1-snap · /out online · /work · /pkg · /k = 최종 models · final_assign.json · /lam = fdtx_lam 산출 · /s = 출력): python3 -I final_h3.py
산출 /s/h3/surrogate_G8.pkl · /s/h3/fold_<정책>__k<k>.pkl · /s/h3/h3_freeze.json"""
import sys, os, json, pickle, hashlib, time
import numpy as np
from sklearn.tree import DecisionTreeRegressor
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
FX = "/out/fx/fdtx_v4.py"; FDTX_SHA = "d2517fcc8b03d897204cfb9612bcc1877d54833693098a654320a29fe2edf652"; ASSIGN_SHA = "09fcac66ff39052e7b0be69271ddb6c998ad2a343958c8e4bfb643cccc5d42ef"
if fsha(FX) != FDTX_SHA: raise SystemExit("H3STOP fdtx 해시")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, A0, B0, G, POL = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"]
t0 = time.time(); P_ON, P_OFF, A = F["load"](); os.makedirs("/s/h3", exist_ok=True); OUT = {"script": fsha(os.path.abspath(__file__)), "fdtx": FDTX_SHA}
FA = json.load(open("/k/final_assign.json", encoding="utf-8"))["최종 배정"]
if canon(FA) != ASSIGN_SHA: raise SystemExit("H3STOP 최종 배정")
fit_s, cal_s = set(FA["fit"]), set(FA["cal"]); calOn = [P for P in P_ON if P["comp"] in cal_s]
# ① 대리
GP = "/k/E3_GBDT[k=1,m=0.7].pkl"; GD = pickle.load(open(GP, "rb")); GJ = json.load(open("/k/E3_GBDT[k=1,m=0.7].json", encoding="utf-8"))
if fsha(GP) != GJ["학습"]["모델 pkl sha256"]: raise SystemExit("H3STOP G pkl")
Mg, cols = GD["model"], GD["cols"]; th_G = GJ["θ*"]
X, y, w, g, ty = F["stack"]([P for P in P_OFF if P["comp"] in fit_s], cols, "pol")
if set(g.tolist()) - fit_s or not np.isfinite(X).all(): raise SystemExit("H3STOP 학습 행")
pg = np.clip(F["prob"](Mg, X), 1e-6, 1 - 1e-6); lg = np.log(pg / (1 - pg))
reg = DecisionTreeRegressor(max_leaf_nodes=8, min_samples_leaf=20, random_state=20261110).fit(X, lg)
def sur_score(S):
    Xs = S["X"]; ok = np.isfinite(Xs).all(1); out = np.full(len(Xs), np.nan)
    if ok.any(): out[ok] = np.round(1.0 / (1.0 + np.exp(-reg.predict(Xs[ok][:, cols]))), 5)
    return out
der = F["make_der"](GD["rule"]); fG = F["cached"](F["scorer"](Mg, cols)); fS = F["cached"](sur_score)
def derived(f, timerule):
    v = []
    for P in calOn:
        for S in P["sil"][POL]:
            z = np.where(S["held"], np.nan, f(S))
            if timerule: z = der(S["t"], S["e"], z)
            v.append(z[np.isfinite(z)])
    return np.concatenate(v)
vG, vS = derived(fG, False), derived(fS, False)                        # 등록 문면 모집단
vGd, vSd = derived(fG, True), derived(fS, True)                        # 진단: 시간 규칙 뒤
if len(vG) != len(vS): raise SystemExit("H3STOP 대리 · G 유효 tick 수 다름")
q = float(np.mean(vG >= th_G)) if th_G is not None else None
th_S = float(np.quantile(vS, 1 - q, method="linear")) if q is not None else None
q_d = float(np.mean(vGd >= th_G)) if th_G is not None else None
sp = "/s/h3/surrogate_G8.pkl"; pickle.dump({"tree": reg, "cols": cols, "rule": GD["rule"], "θ": th_S, "θ_G": th_G, "q": q, "q 모집단": "보류 제외 · 유한 cal tick(등록 문면)", "q_진단(시간 규칙 뒤)": q_d, "G pkl": fsha(GP)}, open(sp, "wb"), protocol=4)
RS = OnRegion(calOn, POL, fS, der).count(th_S); RG = OnRegion(calOn, POL, fG, der).count(th_G)
OUT["대리"] = {"pkl sha256": fsha(sp), "잎": int(reg.get_n_leaves()), "학습 행": int(len(lg)), "θ_G": th_G, "q(cal 유효 tick 중 G ≥ θ_G)": q, "θ_대리": th_S, "cal 유효 tick": int(len(vG)),
              "θ 해석": "시간 규칙 적용 뒤 · 보류 제외 · 유한 tick", "cal 응답(G · 대리)": [int(RG["fires"]), int(RS["fires"])], "cal U1.5(G · 대리)": [RG["sa1.5"] / RG["s"], RS["sa1.5"] / RS["s"]]}
print("H3SUR", json.dumps(OUT["대리"], ensure_ascii=False, default=float), flush=True)
# ② 안정성
OUT["안정성"] = {}
for stem, name in (("E3_F8[k=1,m=0.7]", "E3:F8[k=1,m=0.7]"), ("E3_GBDT[k=1,m=0.7]", "E3:GBDT[k=1,m=0.7]")):
    R0 = pickle.load(open(f"/out/fdtx/runs/{stem}.pkl", "rb")); V = R0["spec"]; kind, cl, which = V["kind"], V.get("cols", list(range(6))), V.get("rows", "pol"); rec = {}
    for K in range(5):
        fk = R0["겹"][str(K)]; role = A["역할"][str(K)]
        Xk, yk, wk, gk, tyk = F["stack"]([P for P in P_OFF if role.get(P["comp"]) == "fit"], cl, which)
        wt = F["reweight"](wk, yk, tyk, Xk, V.get("weight"), kind, V["grid"][0]); Mk = F["fit_one"](kind, fk["cfg"], Xk, yk, wt)
        if V.get("refit"): Mk = F["refit"](Mk, Xk, yk, wk, tyk, V["refit"])
        fk_ = F["cached"](F["scorer"](Mk, cl)); dk = F["make_der"](fk["규칙"]); cal_k = [P for P in P_ON if role[P["comp"]] == "cal"]; AG = OnRegion(cal_k, POL, fk_, dk).aggs()
        for lam in G:
            b, _ = sel(AG, lam * A0, lam * B0)
            if (b["θ"] if b else None) != fk["θ"][str(lam)]: raise SystemExit(f"H3STOP θ 재현 {stem} {K} {lam}")
        L = json.load(open(f"/lam/{stem}__k{K}.json", encoding="utf-8")); ls = L["λ*(이 겹 50평가)"]
        th = fk["θ"][f"{ls:.1f}"] if ls is not None else None
        pp = f"/s/h3/fold_{stem}__k{K}.pkl"; pickle.dump({"model": Mk, "cols": cl, "rule": fk["규칙"], "θ": th, "λ*": ls, "겹": K, "정책": name}, open(pp, "wb"), protocol=4)
        rec[str(K)] = {"pkl sha256": fsha(pp), "λ*(겹 50평가)": ls, "θ": th, "θ 재현": "7/7"}
    OUT["안정성"][name] = rec; print("H3FOLD", name, json.dumps(rec, ensure_ascii=False), flush=True)
OUT["초"] = round(time.time() - t0); json.dump(OUT, open("/s/h3/h3_freeze.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); print("H3FREEZEDONE", OUT["초"], flush=True)
