# -*- coding: utf-8 -*-
"""bl_fix — 고정 침묵 재채점(bl_eval.py(96403d3a)의 FIX 두 판만 바로잡음 · 다른 군은 다시 돌리지 않음).
사용(phd-vap1-snap · /out = online · /st 출력): python3 -I bl_fix.py
  ① FIX 원형 1초: cal 적격 여부와 무관하게 **항상** 무음 시작 e + max(0.35, 1.0) 뒤 첫 비보류 tick 에 응답 · outer 5겹 합침 U · 끼어듦 · 발화 중/h 와 원 허용선 초과 여부를 그대로 보고(gate 없음)
  ② FIX 1초 gate 판(bl_eval 의 "FIX d=1.0" 과 같은 뜻 · cal 에서 두 상한(λ 배)을 못 지키면 무응답) — 이름을 바로잡아 보존
  ③ FIX d 선택판: 후보 = 0.35~2.50(0.05 · **정수 색인으로 44개** · bl_eval 은 정수 계산 실수로 2.45 까지 43개) · cal 에서 같은 두 상한으로 U 최대(동률 작은 d) · 후보 없음(None)은 무응답으로 세고 따로 표시
  · 보류 tick 은 응답 시점에서 제외(OnRegion 의 held 마스크 그대로 — 1초 첫 tick 이 보류면 뒤 tick 에 응답)
산출 /st/bl_fix.json · /st/bl_fix_per.jsonl"""
import sys, os, json, hashlib, collections
import numpy as np
def fsha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
FX = "/out/fx/fdtx_v4.py"; _a = sys.argv; sys.argv = ["fdtx_v4.py", "__lib__"]; F = {"__name__": "fdtx_lib", "__file__": FX}
try: exec(compile(open(FX, encoding="utf-8").read(), FX, "exec"), F)
except SystemExit as ex:
    if str(ex) != "모드?": raise
sys.argv = _a
OnRegion, A0, B0, G, POL, addc, ext_fail = F["OnRegion"], F["A0"], F["B0"], F["G"], F["POL"], F["addc"], F["ext_fail"]; WAIT = F["WAIT"][POL]; v0p = F["v0p_derived"]
P_ON, _, A = F["load"]()
fone = F["cached"](lambda S: np.ones(len(S["t"])))
DGRID = [round(0.35 + 0.05 * i, 2) for i in range(44)]; assert DGRID[0] == 0.35 and DGRID[-1] == 2.5 and len(DGRID) == 44
OUT = {"script": fsha(os.path.abspath(__file__)), "fdtx": fsha(FX), "onprep": F["ONP"], "d 후보": DGRID, "판": {}}; PER = []
def met(tot): return {"U1.5": tot["sa1.5"] / tot["s"], "끼어듦": tot["hi"] / tot["h"], "발화 중/h": tot["speech"] / (tot["min"] / 60), "원 허용선 안": not ext_fail(tot), "raw": dict(tot)}
# ① 원형 1초(gate 없음)
tot = {}
for K in range(5):
    role = A["역할"][str(K)]
    for c_ in sorted({P["comp"] for P in P_ON if role[P["comp"]] == "outer"}):
        cc = OnRegion([P for P in P_ON if P["comp"] == c_], POL, fone, v0p(1, 1.0, WAIT)).count(0.5); addc(tot, cc)
        PER.append({"판": "FIX 원형 1초", "겹": K, "성분": c_, **{k: cc[k] for k in ("s", "sa1.5", "h", "hi", "speech", "min", "fires")}})
OUT["판"]["FIX 원형 1초(gate 없음)"] = met(tot); print("BLFIX 원형 1초", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in OUT["판"]["FIX 원형 1초(gate 없음)"].items() if k != "raw"}, flush=True)
# ② · ③ cal 선택판
def select_eval(name, cands):
    R = {"PER": {str(l): {} for l in G}, "self_v": {str(l): [] for l in G}, "겹": {}}
    for K in range(5):
        role = A["역할"][str(K)]; cal = [P for P in P_ON if role[P["comp"]] == "cal"]; byc = collections.defaultdict(list)
        for P in P_ON:
            if role[P["comp"]] == "outer": byc[P["comp"]].append(P)
        asg = F["split_cal"](P_ON, role); half = {h: [P for P in cal if asg[P["comp"]] == h] for h in "AB"}; memo = {}
        def cnt(tag, Ps, d):
            if (tag, d) not in memo: memo[(tag, d)] = OnRegion(Ps, POL, fone, v0p(1, d, WAIT)).count(0.5)
            return memo[(tag, d)]
        def pick(tag, Ps, lam):
            best = None
            for d in cands:
                c = cnt(tag, Ps, d)
                if c["hi"] / c["h"] <= lam * A0 + 1e-12 and c["speech"] / (c["min"] / 60) <= lam * B0 + 1e-9 and (best is None or c["sa1.5"] / c["s"] > best[1] + 1e-15): best = (d, c["sa1.5"] / c["s"])
            return best[0] if best else None
        R["겹"][K] = {}
        for lam in G:
            d = pick("cal", cal, lam); R["겹"][K][str(lam)] = d
            for c_, Ps in byc.items():
                cc = cnt(("o", c_), Ps, d) if d is not None else OnRegion(Ps, POL, fone, v0p(1, 9e9, WAIT)).count(None)
                R["PER"][str(lam)][c_] = cc; PER.append({"판": name, "λ": str(lam), "겹": K, "성분": c_, "d": d, **{k: cc[k] for k in ("s", "sa1.5", "h", "hi", "speech", "min", "fires")}})
            for s_, d_ in (("A", "B"), ("B", "A")):
                ds = pick(s_, half[s_], lam); c = cnt(("h", d_), half[d_], ds) if ds is not None else OnRegion(half[d_], POL, fone, v0p(1, 9e9, WAIT)).count(None)
                R["self_v"][str(lam)].append(ext_fail(c))
    pooled = {}
    for lam in G:
        tot = {}
        for cc in R["PER"][str(lam)].values(): addc(tot, cc)
        pooled[str(lam)] = dict(met(tot), 자기v=float(np.mean(R["self_v"][str(lam)])), 후보없음겹=sum(1 for K in range(5) if R["겹"][K][str(lam)] is None))
    ok = [l for l in G if np.mean(R["self_v"][str(l)]) <= 0.10 + 1e-12]
    OUT["판"][name] = {"pooled": pooled, "겹 d": R["겹"], "자기 λ*": max(ok) if ok else None}
    print("BLFIX", name, {l: (round(pooled[l]["U1.5"], 4), pooled[l]["후보없음겹"]) for l in ("1.0", "0.7", "0.4")}, "λ*", OUT["판"][name]["자기 λ*"], flush=True)
select_eval("FIX 1초 gate 판(cal 에서 상한 못 지키면 무응답)", [1.0])
select_eval("FIX d 선택판(0.35~2.50 · 44후보)", DGRID)
json.dump(OUT, open("/st/bl_fix.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
with open("/st/bl_fix_per.jsonl", "w", encoding="utf-8") as fo:
    for r in PER: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("BLFIXDONE", flush=True)
