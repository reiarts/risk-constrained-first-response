# -*- coding: utf-8 -*-
"""confirm_report — 확인 실행기 보고 단계: 가용성 깔때기 · 경량판 상세(측정 보조).
깔때기(참조 사건마다 · 정책 F · G · B): ⓐ 조각에 tick 기록 있음 ⓑ 사건 구간 [t0, t0 + gap) 에 tick 있음 ⓒ 그중 6특징 유한 ⓓ 보류 아님 · 시간 규칙 뒤 적격
  ⓔ 정책 응답(그 사건 구간의 첫 응답) · shift 는 ⓕ 1.5초 안 성공. 단계별 수를 shift · hold 로 나눠 낸다. tick 기록 없는 조각 수 · 무응답 조각 수도 낸다.
  ⚠ 의도된 무기회 · 오프라인 · 실행 실패의 구분: 실행 실패는 앞 단계 완료 검사가 멈추므로 여기 오는 기록 없음 = 정상 slot 미형성(무기회)이다.
경량판 상세: p_now 프레임 |차|(VAP npz 원판 대 경량판 · 둘 다 유한) · logit VAP 열 |차|(onprep X[:,0]) · F8 같은 쉼 응답 여부 · 응답 시각 일치 · 둘 다 응답한 쉼의 시각 차.
사용(phd-vap1-snap): python3 -I confirm_report.py <fdtx_v4.py> <onprep pkl> <onprep q8 pkl | -> <VAP 원판 폴더> <VAP 경량판 폴더 | -> <모형 폴더> <policies.json> <출력 json>"""
import sys, os, json, pickle, hashlib
import numpy as np
FXP, ONP, ONQ, VO, VQ, MD, POLF, OUT = sys.argv[1:9]
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def stop(m): print("REPORTSTOP", m, flush=True); sys.exit(2)
if os.path.exists(OUT): stop("이미 있음")
_a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FXP}
try: exec(compile(open(FXP, encoding="utf-8").read(), FXP, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, POL, v0p, WAIT = F["OnRegion"], F["POL"], F["v0p_derived"], F["WAIT"][F["POL"]]
def load(p): X = pickle.load(open(p, "rb")); return X[0] if isinstance(X, tuple) else X
P_ON = load(ONP); REG = {p["키"]: p for p in json.load(open(POLF, encoding="utf-8"))["정책"]}
def fV0(S):
    X = S["X"]; ok = np.isfinite(X).all(1); o = np.full(len(X), np.nan); o[ok] = np.round(1.0 / (1.0 + np.exp(-X[ok, 0])), 5); return o
def sc(key):
    p = REG[key]
    if p["점수"] == "model":
        D = pickle.load(open(f"{MD}/{p['모형 pkl']}", "rb"))
        if fsha(f"{MD}/{p['모형 pkl']}") != p["모형 pkl sha256"]: stop(f"pkl {key}")
        return F["cached"](F["scorer"](D["model"], D["cols"])), F["make_der"](D["rule"]), p["θ"]
    return F["cached"](fV0), v0p(1, p["시간 규칙"]["m"], WAIT), p["θ"]
res = {"script": fsha(os.path.abspath(__file__)), "onprep": fsha(ONP), "깔때기": {}}
# ── 깔때기 ──
for key in ("F", "G", "B"):
    f, der, th = sc(key); C = {lab: dict.fromkeys(("사건", "ⓐ tick 기록 조각", "ⓑ 구간 tick", "ⓒ 특징 유효", "ⓓ 적격", "ⓔ 응답", "ⓕ 1.5초 안 성공"), 0) for lab in ("shift", "hold")}
    nrec = nnofire = 0
    for P in P_ON:
        sil = P["sil"][POL]; has = any(len(S["t"]) for S in sil); nrec += not has
        ev = {j: {"b": False, "c": False, "d": False, "e": None} for j in range(len(P["refs"]))}
        anyfire = False
        for S in sil:
            if not len(S["t"]): continue
            z = der(S["t"], S["e"], np.where(S["held"], np.nan, f(S))); fin = np.isfinite(S["X"]).all(1)
            hit = np.flatnonzero(np.nan_to_num(z, nan=-1.0) >= th) if th is not None else np.zeros(0, int)
            first = int(hit[0]) if len(hit) else None
            if first is not None: anyfire = True
            for q, k in enumerate(S["ri"]):
                if k < 0: continue
                e = ev[int(k)]; e["b"] = True; e["c"] |= bool(fin[q]); e["d"] |= bool(np.isfinite(z[q]))
            if first is not None and S["ri"][first] >= 0:
                k = int(S["ri"][first]); t0 = P["refs"][k][0]; lat = float(S["t"][first]) - t0
                if ev[k]["e"] is None or lat < ev[k]["e"]: ev[k]["e"] = lat
        nnofire += not anyfire
        for j, (t0, g, lab) in enumerate(P["refs"]):
            c = C[lab]; e = ev[j]; c["사건"] += 1; c["ⓐ tick 기록 조각"] += has; c["ⓑ 구간 tick"] += e["b"]; c["ⓒ 특징 유효"] += e["c"]; c["ⓓ 적격"] += e["d"]
            c["ⓔ 응답"] += e["e"] is not None; c["ⓕ 1.5초 안 성공"] += (lab == "shift" and e["e"] is not None and e["e"] < 1.5)
    tot = OnRegion(P_ON, POL, f, der).count(th)
    if C["shift"]["ⓕ 1.5초 안 성공"] != tot["sa1.5"]: stop(f"깔때기 성공 수 ≠ 계수기 {key} {C['shift']['ⓕ 1.5초 안 성공']} {tot['sa1.5']}")
    res["깔때기"][key] = {"정책": REG[key]["이름"], "θ": th, "shift": C["shift"], "hold": C["hold"], "tick 기록 없는 조각(무기회)": nrec, "응답 0 조각": nnofire, "조각": len(P_ON)}
# ── 경량판 상세 ──
if ONQ != "-" and VQ != "-":
    Q = load(ONQ); fF, derF, thF = sc("F"); dp = []
    for P in P_ON:
        a, b = np.load(f"{VO}/{P['piece']}.npz"), np.load(f"{VQ}/{P['piece']}.npz")
        for k in ("p0", "p1"):
            x, y = a[k].astype(np.float64), b[k].astype(np.float64); m = np.isfinite(x) & np.isfinite(y); dp.append(np.abs(x[m] - y[m]))
    dp = np.concatenate(dp) if dp else np.zeros(0)
    dl = np.concatenate([np.abs(S1["X"][np.isfinite(S1["X"][:, 0]) & np.isfinite(S2["X"][:, 0]), 0] - S2["X"][np.isfinite(S1["X"][:, 0]) & np.isfinite(S2["X"][:, 0]), 0])
                         for P1, P2 in zip(P_ON, Q) for S1, S2 in zip(P1["sil"][POL], P2["sil"][POL])] or [np.zeros(0)])
    def fire_t(Ps):
        out = []
        for P in Ps:
            for S in P["sil"][POL]:
                if not len(S["t"]): continue
                z = derF(S["t"], S["e"], np.where(S["held"], np.nan, fF(S))); h = np.flatnonzero(np.nan_to_num(z, nan=-1.0) >= thF); out.append(float(S["t"][h[0]]) if len(h) else None)
        return out
    if [x["piece"] for x in P_ON] != [x["piece"] for x in Q]: stop("경량판 조각 순서")
    fo, fq = fire_t(P_ON), fire_t(Q); both = [(a, b) for a, b in zip(fo, fq) if a is not None and b is not None]; dt = np.array([b - a for a, b in both])
    def dist(x): return {"n": int(len(x))} if len(x) == 0 else {"n": int(len(x)), "중앙": float(np.median(x)), "p99": float(np.quantile(x, 0.99)), "최대": float(np.abs(x).max()), "평균": float(np.mean(x))}
    res["경량판 상세"] = {"p_now 프레임 |차|": dist(dp), "logit VAP 열 |차|": dist(dl), "쉼": len(fo), "응답 수(원판 · 경량판)": [sum(a is not None for a in fo), sum(b is not None for b in fq)],
                       "응답 여부 일치": float(np.mean([(a is None) == (b is None) for a, b in zip(fo, fq)])), "응답 시각 일치(무응답 포함)": float(np.mean([a == b for a, b in zip(fo, fq)])),
                       "둘 다 응답": len(both), "둘 다 응답한 쉼의 시각 차(초)": dist(dt), "원판만 응답": sum(a is not None and b is None for a, b in zip(fo, fq)), "경량판만 응답": sum(a is None and b is not None for a, b in zip(fo, fq))}
else: res["경량판 상세"] = {"상태": "경량판 산출 없음(실패 기록은 단계 기록 참조)"}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("REPORTDONE", json.dumps({k: v["shift"]["ⓕ 1.5초 안 성공"] for k, v in res["깔때기"].items()}, ensure_ascii=False), flush=True)
