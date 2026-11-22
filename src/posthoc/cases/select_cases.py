"""SPEC-CASES v0.1 에 따른 그림 16 사례 자동 선택(71517 최종 개발 cal · 동결 F).

사용: python -I select_cases.py <ticks_cal.jsonl> <F.json> <d1_examples.json> <out_dir>
"""
import collections, hashlib, json, math, os, sys
import numpy as np

SRC, FJP, D1P, OUT = sys.argv[1:5]
TH, M0, DL, EPS, SENT = 0.27994, 0.7, 1.5, 1e-9, 10 ** 9
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
hx = lambda v: float.fromhex(v) if isinstance(v, str) else (float("nan") if v is None else float(v))

FJ = json.load(open(FJP, encoding="utf-8"))
NODES = FJ["nodes"]; LP = np.array([[hx(v) for v in r] for r in FJ["leaf_probs"]])

def left_mem(x, thr, mar):
    if not math.isfinite(x):
        return 1.0                       # nanL: 결측은 왼쪽 소속 1
    if mar < 1e-12:
        return 1.0 if x <= thr else 0.0
    z = (x - thr) / mar
    if z <= -1: return 1.0
    if z <= 0: return 1 - 0.5 * (z + 1) ** 2
    if z < 1: return 0.5 * (z - 1) ** 2
    return 0.0

def leaf_w(x):
    w = np.zeros(8)
    def go(i, acc):
        n = NODES[i]
        if "leaf" in n:
            w[n["leaf"]] += acc; return
        l = left_mem(x[n["f"]], hx(n["thr"]), hx(n["mar"]))
        if l > 0: go(n["L"], acc * l)
        if l < 1: go(n["R"], acc * (1 - l))
    go(0, 1.0)
    return w

def score5(x):
    if not all(math.isfinite(v) for v in x):
        return None
    w = leaf_w(x); num = w @ LP[:, 1]; den = w @ LP.sum(1)
    return round(float(num / den), 5) if den > 1e-15 else None

# 0) 검산: 설명 분석 예시(holdout2)의 저장 5자리 점수와 같은가
D1 = json.load(open(D1P, encoding="utf-8")); chk = [0, 0]
for e in D1.values():
    for r in e["기록"]:
        if r["5자리"] is None: continue
        chk[0] += 1; chk[1] += int(score5(r["X"]) != r["5자리"])
assert chk[1] == 0, ("점수 재현 실패", chk)

# 1) cal 전체에서 사건별 상태
cand = collections.defaultdict(list); cnt = collections.Counter(); traces = {}
for line in open(SRC, encoding="utf-8"):
    P = json.loads(line); piece = P["piece"]
    refs = [(hx(r[0]), hx(r[1]), r[2]) for r in P["refs"]]
    per = collections.defaultdict(list)          # ref k → 귀속 tick
    for sid, S in enumerate(P["sil"]):           # 무음 ID = 조각 안 순번(입력에 ID 키 없음)
        e = hx(S["e"])
        fired = False
        for i, k in enumerate(S["ri"]):
            x = [hx(v) for v in S["X"][i]]; t = hx(S["t"][i]); held = bool(S["held"][i])
            s5 = score5(x); tp = t >= e + M0 - EPS
            fire = (not fired) and (not held) and tp and (s5 is not None) and s5 >= TH
            fired = fired or fire
            if k >= 0:
                per[k].append({"t": t, "e": e, "sil": sid, "i": i, "held": held, "tp": tp, "s5": s5, "fin": s5 is not None, "fire": fire})
    for k, (rt, gap, lab) in enumerate(refs):
        T = per.get(k, [])
        fires = [z for z in T if z["fire"]]
        key_fire = (fires[0]["sil"], fires[0]["i"]) if fires else (SENT, SENT)
        rec = {"piece": piece, "ref_t": rt, "ref_k": k, "gap": gap, "label": lab}
        if lab == "shift":
            w = [z for z in T if z["t"] - rt < DL]
            succ = any(z["fire"] and z["t"] - rt < DL for z in T)
            if not w: c = "S2"
            elif not any(not z["held"] for z in w): c = "S3"
            elif not any((not z["held"]) and z["tp"] for z in w): c = "S4"
            elif any((not z["held"]) and z["tp"] and z["fin"] for z in w): c = "S1"
            else: c = None                         # 특징 비유한(분류 4)
            cnt["shift"] += 1; cnt["분류 " + str(c)] += 1; cnt["shift 성공"] += int(succ)
            if c and not succ:
                cand[c].append(((piece, rt, k) + key_fire, rec))
        elif lab == "hold" and fires:
            cand["H1"].append(((piece, rt, k) + key_fire, rec))
        traces[(piece, k)] = {"ref": [rt, gap, lab], "ticks": T}

# 2) 유형별 첫 사건
sel = {}
for c in ("S1", "S2", "S3", "S4", "H1"):
    L = sorted(cand.get(c, []), key=lambda z: z[0])
    if not L:
        sel[c] = {"후보 수": 0, "선택": None, "사유": "해당 유형 없음"}; continue
    key, rec = L[0]
    tr = traces[(rec["piece"], rec["ref_k"])]
    sel[c] = {"후보 수": len(L), "선택 키": [key[0], key[1], key[2], key[3], key[4]], "선택": rec,
              "귀속 판단 시점": [{kk: z[kk] for kk in ("t", "e", "sil", "held", "tp", "s5", "fire")} for z in tr["ticks"]]}

res = {"명세": "SPEC-CASES v0.1", "입력": {"ticks_cal.jsonl": sha(SRC), "F.json": sha(FJP), "d1_examples.json": sha(D1P)},
       "코드": sha(os.path.abspath(__file__)), "정책": {"θ": TH, "규칙": [1, M0]},
       "점수 재현 검산(설명 분석 예시)": {"판단 시점": chk[0], "불일치": chk[1]},
       "cal 집계": dict(cnt), "유형": sel}
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "CASE-SELECTION.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"검산": res["점수 재현 검산(설명 분석 예시)"], "집계": res["cal 집계"], "후보 수": {c: v["후보 수"] for c, v in sel.items()}}, ensure_ascii=False))
