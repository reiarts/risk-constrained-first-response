# -*- coding: utf-8 -*-
"""posthoc_d2a_cross — 대리 교차(H3 보충) 사후 기술 세 가지(71558 확인 실행 저장 onprep · 동결 모형 · CPU · 새 학습 · θ 선택 없음).
 ① D2a: 동결 8잎 대리(frozen/h3/surrogate_G8.pkl · θ_대리 0.41475 = cal 에서 동결 · G 와 같은 시간 규칙)의 실제 정책 계수(88성분 · U/R1/R2 · 관측 gate).
 ② F/G 사건 교차표: 등록 운영점(F θ 0.27994 · G θ 0.33612)에서 790 shift 사건별 1.5초 안 성공(둘 다/F 만/G 만/둘 다 아님) · 대리 · B 도 함께.
 ③ 1.5초 안 적격 기회: 같은 시간 · 가용성 규칙(G 의 시간 규칙 [1, 0.7])에서 각 shift 사건에 '그 사건에 대응하는 · 지연 < 1.5초 · 변환 점수 유한' tick 이 있었는지.
검산(어긋나면 멈춤): F · G · B 의 성분별 계수 = 저장 confirm_counts · 대리 · G 응답 수 = 저장 h3.json(1154 · 728) · 교차표 합 = 저장 성공 수(113 · 139 · 75) · 가법성.
사용: python3 posthoc_d2a_cross.py <fdtx_v4.py> <onprep.pkl> <policies.json> <models> <h3 폴더> <inventory> <confirm_counts.json> <h3.json> <출력 json>"""
import sys, os, json, pickle, hashlib, collections, math
import numpy as np
FX, ONP, POLF, MD, H3D, INV, CNT, H3J, OUT = sys.argv[1:10]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("D2ASTOP", m, flush=True); sys.exit(2)
if os.path.exists(OUT): stop("이미 있음")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL, v0p, WAIT = F["OnRegion"], F["POL"], F["v0p_derived"], F["WAIT"][F["POL"]]
K9 = ("s", "sa1.0", "sa1.5", "sa2.0", "h", "hi", "speech", "min", "fires")
X = pickle.load(open(ONP, "rb")); P_ON = X[0] if isinstance(X, tuple) else X
CM = {r["file"]: r["component"] for r in json.load(open(INV, encoding="utf-8"))}
for Q in P_ON: Q["comp"] = CM[Q["piece"]]
COMPS = sorted(set(CM.values())); BYC = collections.defaultdict(list)
for Q in P_ON: BYC[Q["comp"]].append(Q)
CNTD = json.load(open(CNT, encoding="utf-8")); H3 = json.load(open(H3J, encoding="utf-8"))["① 같은 설명 규모 충실도(G ↔ 8잎 대리)"]
REG = {p["키"]: p for p in json.load(open(POLF, encoding="utf-8"))["정책"]}
FZ = json.load(open(f"{H3D}/h3_freeze.json", encoding="utf-8"))
def model(p, sha):
    if fsha(p) != sha: stop(f"pkl 해시 {os.path.basename(p)}")
    return pickle.load(open(p, "rb"))
GD = model(os.path.join(MD, REG["G"]["모형 pkl"]), REG["G"]["모형 pkl sha256"]); FD = model(os.path.join(MD, REG["F"]["모형 pkl"]), REG["F"]["모형 pkl sha256"])
SD = model(f"{H3D}/surrogate_G8.pkl", FZ["대리"]["pkl sha256"])
if list(GD["rule"]) != [1, 0.7] or list(FD["rule"]) != [1, 0.7]: stop("시간 규칙")
derG, derF = F["make_der"](GD["rule"]), F["make_der"](FD["rule"])
fG = F["cached"](F["scorer"](GD["model"], GD["cols"])); fF = F["cached"](F["scorer"](FD["model"], FD["cols"]))
def sur(S):
    Xs = S["X"]; ok = np.isfinite(Xs).all(1); o = np.full(len(Xs), np.nan)
    if ok.any(): o[ok] = np.round(1.0 / (1.0 + np.exp(-SD["tree"].predict(Xs[ok][:, SD["cols"]]))), 5)
    return o
fS = F["cached"](sur)
def fV0(S):
    Xs = S["X"]; ok = np.isfinite(Xs).all(1); out = np.full(len(Xs), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-Xs[ok, 0])), 5); return out
fB = F["cached"](fV0); derB = v0p(1, REG["B"]["시간 규칙"]["m"], WAIT)
POLS = {"F": (fF, derF, REG["F"]["θ"]), "G": (fG, derG, REG["G"]["θ"]), "대리(G8)": (fS, derG, SD["θ"]), "B": (fB, derB, REG["B"]["θ"])}
if abs(SD["θ"] - FZ["대리"].get("θ", SD["θ"])) > 0 or abs(SD["θ"] - H3["θ_대리"]) > 0: stop("대리 θ ≠ 동결/H3")
res = {"지위": "사후 기술 · 확인 결과 해석 불변 · 가설 · 최적 대리 판정 없음", "입력 sha256": {"onprep": fsha(ONP), "policies": fsha(POLF), "h3_freeze": fsha(f"{H3D}/h3_freeze.json"),
       "surrogate": fsha(f"{H3D}/surrogate_G8.pkl"), "confirm_counts": fsha(CNT), "h3.json": fsha(H3J), "fdtx": fsha(FX)}, "script sha256": fsha(os.path.abspath(__file__)),
       "θ": {k: v[2] for k, v in POLS.items()}}
# ① 성분별 계수
PER = {}
for k, (f, d, th) in POLS.items():
    per = {c: {q: float(OnRegion(BYC[c], POL, f, d).count(th)[q]) for q in K9} for c in COMPS}
    tot = OnRegion(P_ON, POL, f, d).count(th)
    for q in K9:
        if abs(sum(per[c][q] for c in COMPS) - tot[q]) > 1e-6: stop(f"가법성 {k} {q}")
    if k in ("F", "G", "B"):
        sc = CNTD["policies"][k]["counts"]
        for c in COMPS:
            for q in K9:
                if abs(per[c][q] - sc[c][q]) > 1e-6: stop(f"저장 계수 불일치 {k} {c} {q}")
    PER[k] = per
    res.setdefault("① 정책 계수(합계)", {})[k] = {q: float(tot[q]) for q in K9}
if int(res["① 정책 계수(합계)"]["대리(G8)"]["fires"]) != H3["응답 수(G · 대리)"][1] or int(res["① 정책 계수(합계)"]["G"]["fires"]) != H3["응답 수(G · 대리)"][0]: stop("응답 수 ≠ h3")
A0 = 127 / 2448; B0 = 41 / 5.365361111111111
n = len(COMPS); idx = np.random.default_rng(20261110).integers(0, n, (10000, n))
def arr(k): return {q: np.array([PER[k][c][q] for c in COMPS]) for q in K9}
def met(a, i):
    return {"U1.5": 100 * a["sa1.5"][i].sum(-1) / a["s"][i].sum(-1), "R1": 100 * a["hi"][i].sum(-1) / a["h"][i].sum(-1), "R2": a["speech"][i].sum(-1) / (a["min"][i].sum(-1) / 60)}
pt = {k: met(arr(k), slice(None)) for k in POLS}; bt = {k: met(arr(k), idx) for k in POLS}
res["① 지표"] = {k: {**{m: float(v) for m, v in pt[k].items()}, "관측 gate(R1 ≤ 5.19% · R2 ≤ 7.64/h)": bool(pt[k]["R1"] <= 100 * A0 + 1e-9 and pt[k]["R2"] <= B0 + 1e-9)} for k in POLS}
res["① 대비(점별 사후 95%)"] = {}
for a, b in (("대리(G8)", "F"), ("대리(G8)", "G"), ("대리(G8)", "B")):
    res["① 대비(점별 사후 95%)"][f"{a} − {b}"] = {m: {"차이": float(pt[a][m] - pt[b][m]), "95%": [float(x) for x in np.percentile(bt[a][m] - bt[b][m], [2.5, 97.5])]} for m in ("U1.5", "R1", "R2")}
# ② 사건 교차표
def succ(f, d, th):
    R = OnRegion(P_ON, POL, f, d)
    cnt = np.add.reduceat((R.AV < th).astype(np.int64), R.SS); fired = cnt < R.SL; tk = R.AT[R.SS[fired] + cnt[fired]]
    lab = R.LAB[tk]; rid = R.RID[tk]; sm = lab == 2; best = np.full(R.NREF, np.inf); np.minimum.at(best, rid[sm], R.LAT[tk][sm])
    return best < 1.5
lab_ref = np.array([1 if r[2] == "hold" else 2 for P in P_ON for r in P["refs"]], np.int8); shift = lab_ref == 2
if int(shift.sum()) != int(sum(CNTD["policies"]["F"]["counts"][c]["s"] for c in COMPS)): stop("shift 수")
SUC = {k: succ(*v) & shift for k, v in POLS.items()}
for k in ("F", "G", "B"):
    if int(SUC[k].sum()) != int(sum(CNTD["policies"][k]["counts"][c]["sa1.5"] for c in COMPS)): stop(f"성공 수 ≠ 저장 {k}")
def cross(a, b):
    A, B = SUC[a], SUC[b]
    return {"둘 다": int((A & B).sum()), f"{a} 만": int((A & ~B & shift).sum()), f"{b} 만": int((~A & B & shift).sum()), "둘 다 아님": int((~A & ~B & shift).sum()), "shift": int(shift.sum())}
res["② 사건 교차표(1.5초 안 성공)"] = {f"{a} × {b}": cross(a, b) for a, b in (("F", "G"), ("F", "대리(G8)"), ("G", "대리(G8)"), ("F", "B"), ("G", "B"))}
res["② 합집합"] = {"F ∪ G": int((SUC["F"] | SUC["G"]).sum()), "F ∪ G ∪ B": int((SUC["F"] | SUC["G"] | SUC["B"]).sum())}
# ③ 1.5초 안 적격 기회(시간 규칙 [1, 0.7] · G 점수의 유한 무늬 = 6특징 유한 · 보류 아님 · 규칙 창 안)
elig = np.zeros(len(lab_ref), bool); rb = 0; any_tick = np.zeros(len(lab_ref), bool)
for P in P_ON:
    for S in P["sil"][POL]:
        v = derG(S["t"], S["e"], np.where(S["held"], np.nan, fG(S)))
        for i, k in enumerate(S["ri"]):
            if k < 0: continue
            lat = S["t"][i] - P["refs"][k][0]
            if lat < 1.5: any_tick[rb + k] = True
            if lat < 1.5 and np.isfinite(v[i]): elig[rb + k] = True
    rb += len(P["refs"])
res["③ 1.5초 안 기회"] = {"shift": int(shift.sum()), "1.5초 안 tick 있음": int((any_tick & shift).sum()), "1.5초 안 적격 tick 있음(시간 규칙 [1,0.7])": int((elig & shift).sum()),
                       "성공 중 적격 밖(0 이어야 함)": {k: int((SUC[k] & ~elig).sum()) for k in ("F", "G", "대리(G8)")}}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("D2ADONE", json.dumps({"지표": res["① 지표"], "교차": res["② 사건 교차표(1.5초 안 성공)"]["F × G"], "합집합": res["② 합집합"], "기회": res["③ 1.5초 안 기회"]}, ensure_ascii=False))
print(json.dumps(res["① 대비(점별 사후 95%)"], ensure_ascii=False))
