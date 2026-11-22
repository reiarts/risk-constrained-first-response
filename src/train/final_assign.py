# -*- coding: utf-8 -*-
"""final_assign — 최종 fit/cal 배정 + 점검(71517 만 · 확인 자료 안 씀 · 학습 · 채점 없음).
사용(phd-vap1-snap · /out = online · /s = 산출 폴더): python3 -I final_assign.py
  ① 재현 검사: s32b_cv.build_prep 의 assign 을 그대로 옮긴 함수로 개발 5겹(성분→겹 · 겹별 fit/cal/outer 역할)을 prep.pkl 기록과 같게 다시 만든다(다르면 FINALSTOP).
  ② 최종 배정: 같은 함수 · clean 성분 전체 · 비율 [2/3, 1/3] 한 번 → fit / cal. 목록 sha256(json sort_keys · ensure_ascii False).
  ③ 점검: 역할별 성분 · 조각 · 원천별 시간 · 오프라인 참조 사건(shift / hold) · 실시간 유효 성분 · 실시간 분모(shift 쉼 s · hold 쉼 h · 분 min).
  ④ 실시간 tick 이 없는 clean 성분 분류(결과 보기 전 고정 규칙):
     (a) 조각이 전부 dev 원천 → "오프라인 전용(설계 · dev 원천은 실시간 스트림 없음)"
     (b) 비-dev 조각이 있으나 모두 특징 없음(t 없음 = 원 스트림 skip) → "원 스트림 skip(설계)"
     (c) 그 밖(특징 있는 비-dev 조각이 onprep 에 없음) → "실행 실패 의심" — 분모에서 조용히 빼지 않고 목록으로 보고.
     실시간 성분 안에서도 특징 있는 비-dev 조각이 onprep 에 빠졌으면 "부분 누락" 으로 따로 센다.
  분포가 나빠도 다른 배정으로 바꾸지 않는다(대체 규칙 없음).
산출 /s/final_assign.json"""
import sys, os, json, hashlib, collections
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def canon(x): return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL = F["OnRegion"], F["POL"]
P_ON, P_OFF, A = F["load"]()
excl = set(A["제외"]); comps = sorted({P["comp"] for P in P_OFF}); clean = [c for c in comps if c not in excl]
hrs = {c: {"dev": 0.0, "tr": 0.0} for c in clean}
for P in P_OFF:
    if P["comp"] in hrs: hrs[P["comp"]]["dev" if P["src"] == "dev" else "tr"] += P["min"] / 60
def assign(cs, shares):  # s32b_cv.py build_prep 의 assign 과 같은 식(줄 단위로 옮김)
    B = [{"dev": 0.0, "tr": 0.0} for _ in shares]; out = {}
    T = {k: sum(hrs[c][k] for c in cs) for k in ("dev", "tr")}
    for c in sorted(cs, key=lambda c: (-(hrs[c]["dev"] + hrs[c]["tr"]), c)):
        def score(b): return sum((B[b][k] + hrs[c][k]) / max(1e-9, shares[b] * T[k]) for k in ("dev", "tr") if T[k] > 0 and hrs[c][k] > 0)
        bb = min(range(len(shares)), key=lambda b: (score(b), sum(B[b].values()), b)); out[c] = bb
        for k in ("dev", "tr"): B[bb][k] += hrs[c][k]
    return out, B
# ① 재현
fold_of, FB = assign(clean, [0.2] * 5)
if fold_of != A["성분→겹"]: print("FINALSTOP 성분→겹 재현 실패", flush=True); sys.exit(2)
for k in range(5):
    pool = [c for c in clean if fold_of[c] != k]; rr, _ = assign(pool, [2 / 3, 1 / 3])
    ro = {c: ("fit" if v == 0 else "cal") for c, v in rr.items()}; ro.update({c: "outer" for c in clean if fold_of[c] == k})
    if ro != A["역할"][str(k)]: print("FINALSTOP 겹 역할 재현 실패", k, flush=True); sys.exit(2)
# ② 최종 배정
rr, RB = assign(clean, [2 / 3, 1 / 3]); fin = {"fit": sorted(c for c, v in rr.items() if v == 0), "cal": sorted(c for c, v in rr.items() if v == 1)}
# ③ 점검
def f0(S):
    X = S["X"]; ok = np.isfinite(X).all(1); out = np.full(len(X), np.nan); out[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return out
f = F["cached"](f0); der = F["v0p_derived"](1, 0.7, F["WAIT"][POL])
on_key = {(P["src"], P["piece"]) for P in P_ON}; on_comp = {P["comp"] for P in P_ON}
def stats(cs):
    cs = set(cs); off = [P for P in P_OFF if P["comp"] in cs]; on = [P for P in P_ON if P["comp"] in cs]
    src_min = collections.Counter(); src_n = collections.Counter(); ref = collections.Counter()
    for P in off:
        src_min[P["src"]] += P["min"]; src_n[P["src"]] += 1
        for *_, lb in P["refs"]: ref[lb] += 1
    c0 = OnRegion(on, POL, f, der).count(None) if on else {"s": 0, "h": 0, "min": 0}
    return {"성분": len(cs), "조각": len(off), "원천별 조각": dict(src_n), "원천별 시간(h)": {s: round(m / 60, 4) for s, m in src_min.items()},
            "dev/tr 시간(h)": {"dev": round(sum(hrs[c]["dev"] for c in cs), 4), "tr": round(sum(hrs[c]["tr"] for c in cs), 4)},
            "오프라인 참조 사건": dict(ref), "실시간 유효 성분": len(cs & on_comp), "실시간 조각": len(on),
            "실시간 분모": {"shift 쉼 s": float(c0["s"]), "hold 쉼 h": float(c0["h"]), "분 min": float(c0["min"])}}
chk = {r: stats(fin[r]) for r in ("fit", "cal")}
# 개발 겹 cal 비교(같은 계산)
dev_cal = {str(k): stats([c for c, v in A["역할"][str(k)].items() if v == "cal"]) for k in range(5)}
# ④ 실시간 없는 성분 분류
cls = {}; part = []
for c in clean:
    off = [P for P in P_OFF if P["comp"] == c]; nd = [P for P in off if P["src"] != "dev"]
    nd_feat_missing = [P["piece"] for P in nd if P.get("t") is not None and (P["src"], P["piece"]) not in on_key]
    if c not in on_comp:
        if not nd: k_ = "(a) 오프라인 전용(설계)"
        elif all(P.get("t") is None for P in nd): k_ = "(b) 원 스트림 skip(설계)"
        else: k_ = "(c) 실행 실패 의심"
        cls[c] = {"분류": k_, "조각": len(off), "원천": dict(collections.Counter(P["src"] for P in off)), "시간(h)": round(sum(P["min"] for P in off) / 60, 4),
                  "최종 역할": "fit" if c in fin["fit"] else "cal", "특징 있는데 onprep 없는 비-dev 조각": nd_feat_missing}
    elif nd_feat_missing: part.append({"성분": c, "빠진 조각": nd_feat_missing})
out = {"범위": "71517 · 최종 배정 + 점검 · 학습 · 채점 없음", "script": fsha(os.path.abspath(__file__)), "fdtx": fsha(FX), "onprep": F["ONP"],
       "재현": {"성분→겹": True, "겹 역할 5": True}, "clean 성분": len(clean), "제외 성분": len(excl), "실시간 성분(clean)": len(set(clean) & on_comp),
       "최종 배정": fin, "최종 배정 sha256": canon(fin), "역할 시간 벡터(h)": {"fit": RB[0], "cal": RB[1]},
       "점검": chk, "개발 겹 cal(비교)": dev_cal, "실시간 없는 clean 성분": cls,
       "분류 합계": dict(collections.Counter(v["분류"] for v in cls.values())), "실시간 성분 안 부분 누락": part}
os.makedirs("/s", exist_ok=True); json.dump(out, open("/s/final_assign.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("FINALASSIGN clean", len(clean), "실시간", out["실시간 성분(clean)"], "fit", len(fin["fit"]), "cal", len(fin["cal"]), "sha", out["최종 배정 sha256"][:16], out["분류 합계"], "부분 누락", len(part), flush=True)
for r in ("fit", "cal"): print(r, json.dumps(chk[r], ensure_ascii=False), flush=True)
