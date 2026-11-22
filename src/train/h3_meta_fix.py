# -*- coding: utf-8 -*-
"""h3_meta_fix — H3 ① 대리 θ 의 분위 모집단 정정(메타만 · 대리 재학습 · θ 재최적화 없음 · 개발 자료만).
등록 문면 = 'cal tick: 보류 제외 · 유한 · 가중 없음'(시간 규칙으로 더 빼지 않음) → 그 모집단을 **기본 q** 로 고정하고, 제출판(시간 규칙 뒤)은 진단으로 보존한다.
하는 일: 동결 대리 pkl(v1) 과 최종 G 로 두 모집단의 tick 수 · q · θ_sur(quantile 1 − q · linear) · 실제 sur ≥ θ_sur 비율 · cal 응답 수를 다시 잰다.
  두 θ_sur 가 같아야만(v1 θ 와도 같아야만) 진행 · 트리 바이트(pickle) 불변을 확인 · q 칸만 등록 모집단 값으로 바꾼 v2 pkl 을 쓰고 h3_freeze.json v2 를 쓴다(v1 은 v1/ 로 보존).
사용(phd-vap1-snap · final_h3 과 같은 마운트 /out /work /pkg /k · /s = h3 동결 폴더 rw): python3 -I h3_meta_fix.py"""
import sys, os, json, pickle, hashlib, shutil
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
def stop(m): print("H3FIXSTOP", m, flush=True); sys.exit(2)
FX = "/out/fx/fdtx_v4.py"; S = "/s"
if fsha(FX) != "d2517fcc8b03d897204cfb9612bcc1877d54833693098a654320a29fe2edf652": stop("fdtx 해시")
if os.path.exists(f"{S}/v1"): stop("v1 보존 폴더가 이미 있음(이미 정정함)")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL = F["OnRegion"], F["POL"]
P_ON, P_OFF, A = F["load"]()
FA = json.load(open("/k/final_assign.json", encoding="utf-8"))["최종 배정"]
if canon(FA) != "09fcac66ff39052e7b0be69271ddb6c998ad2a343958c8e4bfb643cccc5d42ef": stop("최종 배정")
calOn = [P for P in P_ON if P["comp"] in set(FA["cal"])]
Z = json.load(open(f"{S}/h3_freeze.json", encoding="utf-8")); sp = f"{S}/surrogate_G8.pkl"
if fsha(sp) != Z["대리"]["pkl sha256"]: stop("대리 pkl 해시")
SD = pickle.load(open(sp, "rb")); GD = pickle.load(open("/k/E3_GBDT[k=1,m=0.7].pkl", "rb"))
if fsha("/k/E3_GBDT[k=1,m=0.7].pkl") != "10ac155a13188973345b78d0d3bdf592b563669519edbee99bd1d3b9ce5ab407": stop("G 해시")
th_G = SD["θ_G"]; der = F["make_der"](GD["rule"]); fG = F["cached"](F["scorer"](GD["model"], GD["cols"]))
def sur(S_):
    Xs = S_["X"]; ok = np.isfinite(Xs).all(1); o = np.full(len(Xs), np.nan)
    if ok.any(): o[ok] = np.round(1.0 / (1.0 + np.exp(-SD["tree"].predict(Xs[ok][:, SD["cols"]]))), 5)
    return o
fS = F["cached"](sur)
def pop(f, timerule):
    v = []
    for P in calOn:
        for S_ in P["sil"][POL]:
            x = np.where(S_["held"], np.nan, f(S_))
            if timerule: x = der(S_["t"], S_["e"], x)
            v.append(x[np.isfinite(x)])
    return np.concatenate(v)
R = {}
for name, tr in (("등록 문면: 보류 제외 · 유한(기본)", False), ("시간 규칙 뒤(진단 · v1 제출판)", True)):
    vG, vS = pop(fG, tr), pop(fS, tr)
    if len(vG) != len(vS): stop(f"G · 대리 tick 수 다름 {name}")
    q = float(np.mean(vG >= th_G)); th = float(np.quantile(vS, 1 - q, method="linear"))
    R[name] = {"tick": int(len(vG)), "q(G ≥ θ_G)": q, "θ_대리": th, "실제 대리 ≥ θ_대리 비율": float(np.mean(vS >= th))}
ths = {v["θ_대리"] for v in R.values()}
if len(ths) != 1 or abs(next(iter(ths)) - SD["θ"]) > 0: stop(f"두 모집단 θ 가 다르거나 v1 θ 와 다름 {ths} · v1 {SD['θ']}")
RG = OnRegion(calOn, POL, fG, der).count(th_G); RS = OnRegion(calOn, POL, fS, der).count(SD["θ"])
os.makedirs(f"{S}/v1"); shutil.copy2(sp, f"{S}/v1/surrogate_G8.pkl"); shutil.copy2(f"{S}/h3_freeze.json", f"{S}/v1/h3_freeze.json")
qreg = R["등록 문면: 보류 제외 · 유한(기본)"]["q(G ≥ θ_G)"]; tree_b = pickle.dumps(SD["tree"], protocol=4)
SD2 = dict(SD); SD2["q"] = qreg; SD2["q 모집단"] = "보류 제외 · 유한 cal tick(등록 문면)"; SD2["q_진단(시간 규칙 뒤)"] = SD["q"]
pickle.dump(SD2, open(sp, "wb"), protocol=4)
if pickle.dumps(pickle.load(open(sp, "rb"))["tree"], protocol=4) != tree_b or pickle.load(open(sp, "rb"))["θ"] != SD["θ"]: stop("v2 pkl 트리 · θ 가 v1 과 다름")
Z["대리"].update({"pkl sha256": fsha(sp), "q(cal 유효 tick 중 G ≥ θ_G)": qreg, "cal 유효 tick": R["등록 문면: 보류 제외 · 유한(기본)"]["tick"],
                 "θ 해석": "등록 문면 모집단(보류 제외 · 유한 · 가중 없음)이 기본 · 시간 규칙 뒤 값은 진단 · 두 모집단 θ_대리 같음 · 트리 · θ 불변(메타만 정정)",
                 "분위 두 모집단": R, "v1 pkl sha256": fsha(f"{S}/v1/surrogate_G8.pkl"),
                 "이산 동점 · 운영점 메모": f"8잎 대리 점수는 동점 질량이 커서 linear quantile 과 ≥ 가 같은 tick 비율을 만들지 않는다 · 쉼별 첫 응답 수 G {int(RG['fires'])} · 대리 {int(RS['fires'])}(+{int(RS['fires']) - int(RG['fires'])} · {100 * (RS['fires'] / RG['fires'] - 1):.2f}%) — 빈도까지 맞춘 같은 운영점이 아님"})
Z["메타 정정"] = {"스크립트 sha256": fsha(os.path.abspath(__file__)), "v1 h3_freeze sha256": fsha(f"{S}/v1/h3_freeze.json")}
json.dump(Z, open(f"{S}/h3_freeze.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("H3FIXDONE", json.dumps(R, ensure_ascii=False), "응답", int(RG["fires"]), int(RS["fires"]), "v2 pkl", fsha(sp)[:16], "freeze", fsha(f"{S}/h3_freeze.json")[:16], flush=True)
