# -*- coding: utf-8 -*-
"""x1_sumorder — F 원 확률의 마지막 합(잎 무게 · leaf_probs 행렬곱 → 행 합 정규화)을 어떤 순서로 해야 원 구현(numpy matmul) 비트가 나오는가(개발 cal tick · 진단).
잎 무게는 fuzzydtree 와 같은 원소별 연산(곱 순서 동일)이라 비트가 같다고 보고, 끝의 8항 합 · 정규화 순서 후보만 바꾼다.
사용: python -I x1_sumorder.py <export 폴더>"""
import sys, json, math
import numpy as np
EXP = sys.argv[1]
F = json.load(open(f"{EXP}/F.json", encoding="utf-8")); N = F["nodes"]; LP = np.array([[float.fromhex(a) for a in r] for r in F["leaf_probs"]]); pos = F["pos"]
def weights(x):
    w = [0.0] * F["n_leaves"]; st = [(0, 1.0)]
    while st:
        i, wt = st.pop(); nd = N[i]
        if "leaf" in nd: w[nd["leaf"]] = wt; continue
        v = x[nd["f"]]; t = float.fromhex(nd["thr"]); m = float.fromhex(nd["mar"]); z = (v - t) / m
        mu = 1.0 if z <= -1.0 else (1.0 - 0.5 * (z + 1.0) ** 2 if z <= 0.0 else (0.5 * (z - 1.0) ** 2 if z < 1.0 else 0.0))
        st.append((nd["R"], wt * (1.0 - mu))); st.append((nd["L"], wt * mu))
    return w
from fractions import Fraction as _Fr
def fma(a, b, c): return float(_Fr(a) * _Fr(b) + _Fr(c))          # 정확 FMA(한 번 반올림 · Fraction → float 은 올바른 반올림)
def seq(w, c, rev=False):
    s = 0.0; idx = range(len(w) - 1, -1, -1) if rev else range(len(w))
    for l in idx: s += w[l] * LP[l][c]
    return s
def seqfma(w, c):
    s = 0.0
    for l in range(len(w)): s = fma(w[l], LP[l][c], s)
    return s
def pair(w, c):
    t = [w[l] * LP[l][c] for l in range(len(w))]
    while len(t) > 1: t = [t[i] + t[i + 1] if i + 1 < len(t) else t[i] for i in range(0, len(t), 2)]
    return t[0]
def lanes(w, c, k):
    acc = [0.0] * k
    for l in range(len(w)): acc[l % k] += w[l] * LP[l][c]
    while len(acc) > 1: acc = [acc[i] + acc[i + 1] if i + 1 < len(acc) else acc[i] for i in range(0, len(acc), 2)]
    return acc[0]
def lanesfma(w, c, k):
    acc = [0.0] * k
    for l in range(len(w)): acc[l % k] = fma(w[l], LP[l][c], acc[l % k])
    while len(acc) > 1: acc = [acc[i] + acc[i + 1] if i + 1 < len(acc) else acc[i] for i in range(0, len(acc), 2)]
    return acc[0]
V = {"순차": lambda w, c: seq(w, c), "역순": lambda w, c: seq(w, c, True), "순차 FMA": seqfma, "쌍별": pair,
     "2갈래": lambda w, c: lanes(w, c, 2), "4갈래": lambda w, c: lanes(w, c, 4), "2갈래 FMA": lambda w, c: lanesfma(w, c, 2), "4갈래 FMA": lambda w, c: lanesfma(w, c, 4),
     "numpy 행 dot": lambda w, c: float(np.dot(np.array(w), LP[:, c])), "numpy 행렬곱 1행": lambda w, c: float((np.array([w]) @ LP)[0, c])}
X = []; ORC = []
for lt, lo in zip(open(f"{EXP}/ticks_cal.jsonl", encoding="utf-8"), open(f"{EXP}/oracle_cal.jsonl", encoding="utf-8")):
    t, o = json.loads(lt), json.loads(lo)
    for S, R in zip(t["sil"], o["sil"]):
        for row, p in zip(S["X"], R["F"]["p"]):
            if p is None: continue
            X.append([float.fromhex(a) for a in row]); ORC.append(float.fromhex(p))
X = X[:20000]; ORC = ORC[:20000]
W = [weights(x) for x in X]
res = {}
for name, f in V.items():
    nb = 0
    for w, r in zip(W, ORC):
        p0, p1 = f(w, 0), f(w, 1); s = p0 + p1; q = (p1 if pos == 1 else p0) / s if s > 1e-15 else (p1 if pos == 1 else p0); q = min(max(q, 1e-6), 1 - 1e-6)
        nb += (q == r)
    res[name] = int(nb)
M = np.array(W) @ LP; Q = np.clip((M[:, pos] / M.sum(1)), 1e-6, 1 - 1e-6); res["numpy 행렬곱 전체(원 방식 · 같은 묶음)"] = int((Q == np.array(ORC)).sum())
print("X1SUMORDER tick", len(X), json.dumps(res, ensure_ascii=False))
