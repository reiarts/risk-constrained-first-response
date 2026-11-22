# -*- coding: utf-8 -*-
"""final_train — 최종 학습 + 최종 cal λ* · θ(71517 만 · 확인 자료 안 씀).
사용(phd-vap1-snap · /out = online(읽기) · /k = 이 스크립트 · final_assign.json · specs · /s = 산출):
  python3 -I final_train.py selftest
  python3 -I final_train.py <정책>      정책 = E3:F8[k=1,m=0.7] · E3:F16[k=1,m=0.7] · E3:GBDT[k=1,m=0.7] · "V0g6 m=0.7"(B = VAP 단독)
절차(미리 정한 그대로 · 결과를 보고 바꾸지 않는다):
  ① 최종 배정 = final_assign.json 의 "최종 배정"(canon sha256 09fcac66… 가 아니면 FINALTRAINSTOP) · fit/cal 비중첩 · clean 안.
  ② 학습: fit 성분의 오프라인 행만 · 격자가 둘 이상이면 개발과 같은 화자 반분 내부 log-loss 선택(fdtx_v4.inner · cfg_from 쓰지 않음) · 표본 가중 없음 · 시간 규칙 [1, 0.7](E3 명세 고정).
     B 는 학습 없음(logit VAP → 시그모이드 · 같은 시간 규칙 · fdtx_lam 의 V0g6 와 같은 점수).
  ③ cal: 실시간 tick 이 있는 cal 성분(이름 정렬) · 공통 반분 = default_rng(20261110) 순열 25개의 앞 ⌊n/2⌋(confirm_gate.halves 와 같은 생성 · 정렬 목록 · canon sha256)
     × 양방향 = 50평가 · 각 평가: 반쪽 S 에서 λ 별 θ(sel · 상한 λα · λβ) → 반대쪽 D 에서 원 α · β 중 하나라도 넘으면 초과.
     반쪽 S 또는 D 의 분모(쉼 s · hold 쉼 h · 시간 min) 가 0 이면 그 평가는 "미판정"(초과로도 미초과로도 세지 않음) — 미판정이 하나라도 있으면 λ* 를 정하지 않고 FINALTRAINSTOP(처리 규칙이 없으므로 사람이 본다).
     λ* = 초과 수 ≤ 5(/50) 인 최대 λ · 없으면 "적격 λ 없음"(대체 규칙 없음 · 그대로 보고). 그 λ 에서 전체 cal 로 θ.
산출 /s/final/<정책>.json(+ 모델 /s/final/models/<정책>.pkl · sha256) — 학습 행 · 양성/음성 · 내부 선택 점수 · cfg · 모델 크기 · λ 별 전체 cal θ · cal 계수 · 초과 수 · 미판정 수 · λ* · θ*."""
import sys, os, json, pickle, time, hashlib
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
G7 = ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5", "0.4"]; MAXEXC = 5; EVALS = 50
ASSIGN_SHA = "09fcac66ff39052e7b0be69271ddb6c998ad2a343958c8e4bfb643cccc5d42ef"; FDTX_SHA = "d2517fcc8b03d897204cfb9612bcc1877d54833693098a654320a29fe2edf652"
POLS = {"E3:F8[k=1,m=0.7]": "specs_r3e.json", "E3:F16[k=1,m=0.7]": "specs_r4.json", "E3:GBDT[k=1,m=0.7]": "specs_r3e.json", "V0g6 m=0.7": None}
def halves(comps, seed=20261110, R=25):  # confirm_gate.halves 와 같은 식
    rng = np.random.default_rng(seed); cs = sorted(comps); out = []
    for _ in range(R):
        pm = rng.permutation(len(cs)); out.append(sorted(cs[i] for i in pm[: len(cs) // 2]))
    return out
def lam_star(cnt):
    ok = [float(l) for l in G7 if cnt[l] <= MAXEXC]; return max(ok) if ok else None
def den_ok(c): return c["s"] > 0 and c["h"] > 0 and c["min"] > 0
if sys.argv[1] == "selftest":
    c = [f"c{i:02d}" for i in range(39)]; a, b = halves(c), halves(list(reversed(c)))
    assert a == b and all(len(h) == 19 for h in a) and len({tuple(h) for h in a}) == 25  # 입력 순서 무관 · 반쪽 크기 · 서로 다름
    assert lam_star({l: (5 if l == "0.7" else (9 if float(l) > 0.7 else 0)) for l in G7}) == 0.7
    assert lam_star({l: (6 if l == "0.7" else (9 if float(l) > 0.7 else 0)) for l in G7}) == 0.6
    assert lam_star({l: 6 for l in G7}) is None
    assert not den_ok({"s": 3, "h": 0, "min": 5.0}) and den_ok({"s": 1, "h": 1, "min": 0.1})
    print("FINALTRAINSELFTEST 5 통과"); sys.exit(0)
NAME = sys.argv[1]
if NAME not in POLS: raise SystemExit("FINALTRAINSTOP 정책 이름")
FX = "/out/fx/fdtx_v4.py"
if fsha(FX) != FDTX_SHA: raise SystemExit("FINALTRAINSTOP fdtx 해시")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, sel, A0, B0, G, POL, ext_fail = F["OnRegion"], F["sel"], F["A0"], F["B0"], F["G"], F["POL"], F["ext_fail"]
t0 = time.time(); P_ON, P_OFF, A = F["load"]()
FA = json.load(open("/k/final_assign.json", encoding="utf-8")); fin = FA["최종 배정"]
if canon(fin) != ASSIGN_SHA or FA["최종 배정 sha256"] != ASSIGN_SHA: raise SystemExit("FINALTRAINSTOP 최종 배정 sha")
excl = set(A["제외"]); clean = {P["comp"] for P in P_OFF} - excl
fit_s, cal_s = set(fin["fit"]), set(fin["cal"])
if fit_s & cal_s or not (fit_s | cal_s) <= clean or len(fit_s) != 87 or len(cal_s) != 45: raise SystemExit("FINALTRAINSTOP 배정 역할")
role = {c: "fit" for c in fit_s}; role.update({c: "cal" for c in cal_s})
info = {}
if NAME == "V0g6 m=0.7":
    def f0(S):
        X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
    f = F["cached"](f0); der = F["v0p_derived"](1, 0.7, F["WAIT"][POL]); info = {"학습": "없음(logit VAP → 시그모이드 · 시간 규칙 [1, 0.7])"}; msha = None
else:
    V = [v for v in json.load(open(f"/k/{POLS[NAME]}", encoding="utf-8")) if v["name"] == NAME]
    if len(V) != 1: raise SystemExit("FINALTRAINSTOP 명세")
    V = V[0]
    if V.get("refit") or V.get("weight") or V.get("derive") != [1, 0.7]: raise SystemExit("FINALTRAINSTOP 명세 범위")
    kind, grid, cols, which = V["kind"], V["grid"], V.get("cols", list(range(6))), V.get("rows", "pol")
    X, y, w, g, ty = F["stack"]([P for P in P_OFF if role.get(P["comp"]) == "fit"], cols, which)
    if not (np.isfinite(X).all() and np.isfinite(w).all() and set(np.unique(y).tolist()) == {0, 1}): raise SystemExit("FINALTRAINSTOP 학습 행")
    if set(g.tolist()) - fit_s: raise SystemExit("FINALTRAINSTOP 학습 행에 fit 밖 성분")
    p, ll = F["inner"](kind, grid, X, y, w, w, g)
    M = F["fit_one"](kind, p, X, y, w); f = F["cached"](F["scorer"](M, cols)); der = F["make_der"]([1, 0.7])
    os.makedirs("/s/final/models", exist_ok=True); mp = f"/s/final/models/{NAME.replace(':', '_').replace('/', '_')}.pkl"
    pickle.dump({"name": NAME, "spec": V, "cfg": p, "model": M, "cols": cols, "rule": [1, 0.7]}, open(mp, "wb"), protocol=4); msha = fsha(mp)
    info = {"명세": V, "cfg": p, "내부 선택 log-loss": ll, "학습 행": int(len(y)), "양성": int(y.sum()), "음성": int((y == 0).sum()), "학습 성분": len(set(g.tolist())),
            "크기": F["size_of"](M, X), "지연 µs": F["latency_us"](M, X), "모델 pkl sha256": msha}
calOn = [P for P in P_ON if role.get(P["comp"]) == "cal"]
if {P["comp"] for P in P_ON if role.get(P["comp"]) == "fit"} & {P["comp"] for P in calOn}: raise SystemExit("FINALTRAINSTOP 실시간 역할 중첩")
comps = sorted({P["comp"] for P in calOn}); H = halves(comps)
# 전체 cal θ
AG = OnRegion(calOn, POL, f, der).aggs(); RC = OnRegion(calOn, POL, f, der); full = {}
for lam in G:
    b, _ = sel(AG, lam * A0, lam * B0); th = b["θ"] if b else None; c = RC.count(th)
    full[str(lam)] = {"θ": th, "cal 계수": {k: float(v) for k, v in c.items()}, "cal U1.5": c["sa1.5"] / c["s"], "cal 두 상한 통과": not ext_fail(c)}
# 25반분 × 양방향
exc = {l: 0 for l in G7}; und = {l: 0 for l in G7}; Uv = {l: [] for l in G7}
for h in H:
    hs = set(h); HA = [P for P in calOn if P["comp"] in hs]; HB = [P for P in calOn if P["comp"] not in hs]
    for Sx, Dx in ((HA, HB), (HB, HA)):
        RS_ = OnRegion(Sx, POL, f, der); AGs = RS_.aggs(); RD = OnRegion(Dx, POL, f, der); s_ok = den_ok(RS_.count(None))
        for lam in G:
            b, _ = sel(AGs, lam * A0, lam * B0); c = RD.count(b["θ"] if b else None)
            if not (s_ok and den_ok(c)): und[str(lam)] += 1; continue
            exc[str(lam)] += int(ext_fail(c)); Uv[str(lam)].append(c["sa1.5"] / c["s"])
if any(und.values()):
    print("FINALTRAINSTOP 미판정 평가", NAME, und, flush=True); json.dump({"정책": NAME, "미판정": und, "초과 수": exc}, open(f"/s/final/STOP_{NAME.replace(':', '_').replace(' ', '_')}.json", "w", encoding="utf-8"), ensure_ascii=False); sys.exit(3)
ls = lam_star(exc); th_star = full[f"{ls:.1f}"]["θ"] if ls is not None else None
out = {"정책": NAME, "script": fsha(os.path.abspath(__file__)), "fdtx": FDTX_SHA, "onprep": F["ONP"], "최종 배정 sha256": ASSIGN_SHA,
       "학습": info, "cal 성분(실시간)": comps, "cal 성분 수(배정 · 실시간)": [len(cal_s), len(comps)], "반분 sha256": canon(H), "평가": EVALS,
       "초과 수": exc, "미판정 수": und, "반분 U 평균": {l: (float(np.mean(v)) if v else None) for l, v in Uv.items()},
       "λ*": ls, "적격": ls is not None, "θ*": th_star, "전체 cal": full, "초": round(time.time() - t0)}
os.makedirs("/s/final", exist_ok=True); json.dump(out, open(f"/s/final/{NAME.replace(':', '_').replace('/', '_').replace(' ', '_')}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("FINALTRAIN", NAME, "λ*", ls, "θ*", th_star, "초과", exc, "cfg", info.get("cfg"), out["초"], flush=True)
