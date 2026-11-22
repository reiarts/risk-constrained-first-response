# -*- coding: utf-8 -*-
"""posthoc_lamcount31 — 운영점 재계수 · 71631 성인 통화 자료: 저장 onprep31 의 **주 판(전체 유효 창)** 48성분에 등록 동결 정책표의 λ 별 θ 격자(71517 최종 cal)를
그대로 적용해 F · G · B 의 성분별 · λ 별 계수와 공통 보정 예산 표(F − G · F − B · 점별 사후 구간)를 낸다. 계수 식 = 확인 실행 채점 코드 confirm_score31.py count(f2d… 와 같은 OnRegion · 정책 함수).
새 θ · λ 선택 · 재보정 곡선 · 보간 없음. 검산: 원 θ(λ*) 의 성분별 계수 = 저장 counts31_v0_r1.json · 가법성 · 분모 같음.
사용: python3 -I posthoc_lamcount31.py <fdtx> <policies.json> <모형 폴더> <onprep31.pkl> <counts31_v0_r1.json> <출력 json>"""
import sys, os, json, pickle, hashlib
import numpy as np
FXP, POLF, MD, ONP, CNT, OUT = sys.argv[1:7]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("B331STOP", m, flush=True); sys.exit(2)
if os.path.exists(OUT): stop("이미 있음")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FXP}
try: exec(compile(open(FXP, encoding="utf-8").read(), FXP, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL = F["OnRegion"], F["POL"]; WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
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
    stop(f"지원 밖 {key}")
X = pickle.load(open(ONP, "rb")); VER = X["판"]; MAIN = [k for k in VER if k.startswith("주")]
if len(MAIN) != 1: stop("주 판 하나가 아님")
MAIN = MAIN[0]; Ps = VER[MAIN]; comps = sorted({P["comp"] for P in Ps})
SC = json.load(open(CNT, encoding="utf-8"))
if SC["components"] != comps: stop("성분 ≠ 저장 계수표")
G7 = ["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]; MAINL = G7[:5]
PER = {}
for key in ("F", "G", "B"):
    f, der = policy(key); grid = REG[key]["θ 격자"]; PER[key] = {}
    if abs(grid[f"{float(REG[key]['λ*']):.1f}"] - REG[key]["θ"]) > 0: stop(f"λ* θ ≠ 격자 {key}")
    for l in G7:
        th = grid[l]; per = {}
        for c in comps:
            cc = OnRegion([P for P in Ps if P["comp"] == c], POL, f, der).count(th); per[c] = {q: float(cc[q]) for q in K9}
        tot = OnRegion(Ps, POL, f, der).count(th)
        for q in K9:
            if abs(sum(per[c][q] for c in comps) - tot[q]) > 1e-6: stop(f"가법성 {key} {l} {q}")
        if th == REG[key]["θ"]:
            for c in comps:
                for q in K9:
                    if abs(per[c][q] - SC["policies"][key]["counts"][c][q]) > 1e-6: stop(f"원 θ 성분 계수 ≠ 저장 {key} {c} {q}")
        PER[key][l] = per
        print("B331LAM", key, l, th, f"U1.5 {int(tot['sa1.5'])}/{int(tot['s'])}", "hi", int(tot["hi"]), "speech", int(tot["speech"]), flush=True)
for key in ("G", "B"):
    for l in G7:
        for c in comps:
            if (PER[key][l][c]["s"], PER[key][l][c]["h"], PER[key][l][c]["min"]) != (PER["F"][l][c]["s"], PER["F"][l][c]["h"], PER["F"][l][c]["min"]): stop("분모 다름")
n = len(comps); idx = np.random.default_rng(20261110).integers(0, n, (10000, n))
A0 = 100 * 127 / 2448; B0 = 41 / 5.365361111111111
def arr(k, l): return {q: np.array([PER[k][l][c][q] for c in comps]) for q in K9}
def met(a, i):
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"U1.5": 100 * a["sa1.5"][i].sum(-1) / a["s"][i].sum(-1), "R1": 100 * a["hi"][i].sum(-1) / a["h"][i].sum(-1), "R2": a["speech"][i].sum(-1) / (a["min"][i].sum(-1) / 60)}
res = {"자료": f"71631 확인 · {MAIN} · 저장 onprep31 · 사후 재계수", "지위": "사후 기술 · 공통 λ ≠ 동일 실제 위험 · 점별 사후 구간 · 다중성 보정 없음 · 가설 판정 없음",
       "성분": n, "입력 sha256": {"onprep31": fsha(ONP), "policies": fsha(POLF), "counts31_v0_r1": fsha(CNT), "fdtx": fsha(FXP)}, "script sha256": fsha(os.path.abspath(__file__)),
       "허용선": {"R1 %": A0, "R2 /h": B0}, "노드": {}, "공통 보정 예산 비교": {}}
for k in ("F", "G", "B"):
    res["노드"][k] = {}
    for l in G7:
        a = arr(k, l); p = met(a, slice(None))
        res["노드"][k][l] = {"θ": REG[k]["θ 격자"][l], **{m: float(v) for m, v in p.items()}, "관측 gate": bool(p["R1"] <= A0 + 1e-9 and p["R2"] <= B0 + 1e-9),
                            "분자": {q: float(a[q].sum()) for q in ("sa1.5", "hi", "speech", "fires")}, "분모": {q: float(a[q].sum()) for q in ("s", "h", "min")}}
for x, y in (("F", "G"), ("F", "B")):
    rows = {}
    for l in G7:
        ax, ay = arr(x, l), arr(y, l); px, py = met(ax, slice(None)), met(ay, slice(None)); bx, by = met(ax, idx), met(ay, idx); r = {"주표" if l in MAINL else "참고": True}
        for m in ("U1.5", "R1", "R2"):
            d = bx[m] - by[m]; ok = np.isfinite(d)
            r[m] = {"차이": float(px[m] - py[m]), "사후 95% 백분위": [float(v) for v in np.percentile(d[ok], [2.5, 97.5])], "유효": int(ok.sum())}
        rows[l] = r
    res["공통 보정 예산 비교"][f"{x} − {y}"] = rows
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("B331DONE", fsha(OUT)[:16])
for k, rows in res["공통 보정 예산 비교"].items():
    print(k, " | ".join(f"λ{l} {r['U1.5']['차이']:+.2f} [{r['U1.5']['사후 95% 백분위'][0]:+.2f},{r['U1.5']['사후 95% 백분위'][1]:+.2f}]" for l, r in rows.items()))
for k in ("F", "G", "B"):
    print(k, " | ".join(f"{l}: U{v['U1.5']:.2f} R1 {v['R1']:.2f} R2 {v['R2']:.2f} {'O' if v['관측 gate'] else 'X'}" for l, v in res["노드"][k].items()))
