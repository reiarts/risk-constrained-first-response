# -*- coding: utf-8 -*-
"""confirm_h3 — 확인 실행기 단계: H3 ① 같은 설명 규모 충실도 · ② 예측 · 정책 안정성(측정 보조 · 확증 아님).
① G(최종 GBDT · θ*) 대 8잎 대리(frozen/h3/surrogate_G8.pkl · cal 분위 θ · 시간 규칙 G 와 같음 · 확인에서 다시 맞추지 않음)의 **같은 쉼 응답 여부**:
   일치율 · 응답 집합 Jaccard · G 응답 재현율(G 가 응답한 쉼 중 대리도 응답) · 2×2 혼동표 · tick 점수 스피어만(보류 제외 · 시간 규칙 적용 뒤 유한) ·
   상위 1% · 5% tick 꼬리 Jaccard. F 자기 재생은 **구조적 사실로 표기만** 한다(계산한 검증 수치가 아님) — 개발 관측 재생 근거는 이식판 대조,
   수치 경계 제한(F 원 구현의 계산 경로 의존 1ulp · 경계 규약 점수 보존 미충족)을 함께 적는다. θ_대리의 분위 모집단 = 보류 제외 · 유한 cal tick(h3_freeze v2).
② F8 · G 각각 개발 5겹 모형(frozen/h3/fold_*.pkl · 겹 50평가 λ* 의 θ) + 최종 모형(θ*) 6개의 쉼별 응답 여부: 쌍별 일치율 평균 · 6개 모두 일치 비율 · 겹별 대 최종 일치.
   응답 tick · 시각은 비교하지 않는다(응답 여부만). 무응답이 다수라 일치율이 높아질 수 있으므로 **쌍마다 응답 집합 Jaccard · 양성 합집합 분모** 와
   응답 수를 함께 낸다. 모든 모형의 쉼 정렬(SS · SL)이 같은지 확인하고, 합집합 0 이면 Jaccard = None(미평가).
사용(phd-vap1-snap · /out 동결 code/out): python3 -I confirm_h3.py <fdtx_v4.py> <onprep pkl> <모형 폴더(F8 · G pkl)> <h3 폴더> <출력 json>"""
import sys, os, json, pickle, hashlib, itertools
import numpy as np
from scipy.stats import spearmanr
FXP, ONP, MD, H3D, OUT = sys.argv[1:6]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("H3STOP", m, flush=True); sys.exit(2)
if os.path.exists(OUT): stop("이미 있음")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FXP}
try: exec(compile(open(FXP, encoding="utf-8").read(), FXP, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL = F["OnRegion"], F["POL"]
X = pickle.load(open(ONP, "rb")); P_ON = X[0] if isinstance(X, tuple) else X
FZ = json.load(open(f"{H3D}/h3_freeze.json", encoding="utf-8"))
ALIGN = {}
def fires(f, der, th):
    """쉼(tick ≥ 1)마다 응답 여부 · OnRegion 과 같은 first-fire 규칙(θ 없음 = 무응답). 쉼 정렬(쉼별 tick 수 · 순서)이 모든 모형에서 같아야 한다."""
    R = OnRegion(P_ON, POL, f, der)
    sig = [int(len(S["t"])) for P in P_ON for S in P["sil"][POL] if len(S["t"])]
    if "sig" not in ALIGN: ALIGN["sig"] = sig
    elif ALIGN["sig"] != sig or len(R.SS) != len(sig): stop("쉼 정렬이 모형마다 다름")
    if len(R.SS) != len(sig): stop("쉼 수 ≠ tick 있는 쉼 수")
    if th is None or len(R.SS) == 0: return np.zeros(len(R.SS), bool)
    cnt = np.add.reduceat((R.AV < th).astype(np.int64), R.SS); return cnt < R.SL
def tickvals(f, der):
    v = []
    for P in P_ON:
        for S in P["sil"][POL]:
            z = der(S["t"], S["e"], np.where(S["held"], np.nan, f(S))); v.append(z)
    return np.concatenate(v) if v else np.zeros(0)
def model(p, sha=None):
    if sha and fsha(p) != sha: stop(f"pkl 해시 {os.path.basename(p)}")
    return pickle.load(open(p, "rb"))
def agree(a, b):
    n = len(a); both = int((a & b).sum()); ua = int((a | b).sum())
    return {"쉼": n, "일치율": float(np.mean(a == b)) if n else None, "응답 집합 Jaccard": (both / ua) if ua else None,
            "혼동표[G 응답 · 대리 응답]": {"둘 다": both, "G 만": int((a & ~b).sum()), "대리만": int((~a & b).sum()), "둘 다 무응답": int((~a & ~b).sum())},
            "G 응답 재현율": (both / int(a.sum())) if a.sum() else None, "응답 수(G · 대리)": [int(a.sum()), int(b.sum())]}
res = {"script": fsha(os.path.abspath(__file__)), "onprep": fsha(ONP), "h3_freeze": fsha(f"{H3D}/h3_freeze.json")}
# ① 충실도
GD = model(f"{MD}/E3_GBDT[k=1,m=0.7].pkl"); SD = model(f"{H3D}/surrogate_G8.pkl", FZ["대리"]["pkl sha256"])
der = F["make_der"](GD["rule"]); fG = F["cached"](F["scorer"](GD["model"], GD["cols"]))
def sur(S):
    Xs = S["X"]; ok = np.isfinite(Xs).all(1); o = np.full(len(Xs), np.nan)
    if ok.any(): o[ok] = np.round(1.0 / (1.0 + np.exp(-SD["tree"].predict(Xs[ok][:, SD["cols"]]))), 5)
    return o
fS = F["cached"](sur); thG, thS = SD["θ_G"], SD["θ"]
a, b = fires(fG, der, thG), fires(fS, der, thS); r1 = agree(a, b)
vg, vs = tickvals(fG, der), tickvals(fS, der); ok = np.isfinite(vg) & np.isfinite(vs)
if not np.array_equal(np.isfinite(vg), np.isfinite(vs)): stop("G · 대리 유효 tick 무늬 다름")
r1["tick 스피어만"] = float(spearmanr(vg[ok], vs[ok]).correlation) if ok.sum() > 2 else None; r1["유효 tick"] = int(ok.sum())
for qq in (0.01, 0.05):
    k = max(1, int(round(qq * ok.sum()))); ig = set(np.argsort(-vg[ok], kind="stable")[:k].tolist()); is_ = set(np.argsort(-vs[ok], kind="stable")[:k].tolist())
    r1[f"상위 {int(qq * 100)}% tick 꼬리 Jaccard"] = len(ig & is_) / len(ig | is_)
FD = model(f"{MD}/E3_F8[k=1,m=0.7].pkl")
r1["F 자기 재생"] = {"상태": "구조적 사실(계산한 비교 아님 · 수치를 보고하지 않음)", "근거": "F 의 점수 = 모형 출력 자체(대리 없음) · 개발 관측 재생은 이식판 대조(이식판 5자리 점수 · 첫 응답 · 9계수 보존)",
                    "제한": "F 원 구현의 부동소수 결과가 계산 경로에 따라 마지막 자리에서 달라지는 관측 · 경계 규약 전체 점수 보존은 미충족(이식판 대조)"}
r1["θ_대리 분위 모집단"] = {k: v for k, v in FZ["대리"].get("분위 두 모집단", {}).items()}
res["① 같은 설명 규모 충실도(G ↔ 8잎 대리)"] = {**r1, "θ_G": thG, "θ_대리": thS, "대리 잎": FZ["대리"]["잎"]}
# ② 안정성
res["② 예측 · 정책 안정성"] = {}
for stem, name, fin, finth in (("E3_F8[k=1,m=0.7]", "E3:F8[k=1,m=0.7]", FD, None), ("E3_GBDT[k=1,m=0.7]", "E3:GBDT[k=1,m=0.7]", GD, thG)):
    if finth is None:
        pol = json.load(open(f"{H3D}/../policies.json", encoding="utf-8")); finth = next(p["θ"] for p in pol["정책"] if p["이름"] == name)
    M = [("최종", fin, finth)]
    for K in range(5):
        rec = FZ["안정성"][name][str(K)]; D = model(f"{H3D}/fold_{stem}__k{K}.pkl", rec["pkl sha256"]); M.append((f"겹{K}", D, D["θ"]))
    V = {}
    for tag, D, th in M: V[tag] = fires(F["cached"](F["scorer"](D["model"], D["cols"])), F["make_der"](D["rule"]), th)
    tags = list(V); pair = {f"{x}–{y}": float(np.mean(V[x] == V[y])) for x, y in itertools.combinations(tags, 2)}
    jac = {}
    for x, y in itertools.combinations(tags, 2):
        u = int((V[x] | V[y]).sum()); jac[f"{x}–{y}"] = {"Jaccard": (int((V[x] & V[y]).sum()) / u) if u else None, "양성 합집합": u}
    js = [v["Jaccard"] for v in jac.values() if v["Jaccard"] is not None]
    allsame = np.all(np.stack([V[t] for t in tags]) == V[tags[0]], axis=0)
    res["② 예측 · 정책 안정성"][name] = {"모형": tags, "쌍별 일치율 평균": float(np.mean(list(pair.values()))), "6개 모두 일치": float(np.mean(allsame)),
                                         "쌍별 응답 집합 Jaccard 평균": float(np.mean(js)) if js else None, "쌍별 Jaccard · 합집합": jac,
                                         "겹별 대 최종": {t: pair[f"최종–{t}"] for t in tags[1:]}, "응답 수": {t: int(V[t].sum()) for t in tags}, "쉼": int(len(V[tags[0]])), "쌍별": pair,
                                         "해석 주의": "무응답 쉼이 다수라 일치율은 높게 나올 수 있다 — 응답 집합 Jaccard 와 따로 읽는다"}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
S2 = res["② 예측 · 정책 안정성"]
print("H3DONE", json.dumps({"① 일치율": r1["일치율"], "① Jaccard": r1["응답 집합 Jaccard"], "② F 일치 · Jaccard": [S2["E3:F8[k=1,m=0.7]"]["쌍별 일치율 평균"], S2["E3:F8[k=1,m=0.7]"]["쌍별 응답 집합 Jaccard 평균"]],
                            "② G 일치 · Jaccard": [S2["E3:GBDT[k=1,m=0.7]"]["쌍별 일치율 평균"], S2["E3:GBDT[k=1,m=0.7]"]["쌍별 응답 집합 Jaccard 평균"]]}, ensure_ascii=False), flush=True)
