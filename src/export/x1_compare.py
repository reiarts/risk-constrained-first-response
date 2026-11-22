# -*- coding: utf-8 -*-
"""x1_compare — 원 구현(oracle) 대 이식판(Kotlin) 대조(개발 자료만).
사용: python -I x1_compare.py <export 폴더> <이식판 접두(… .ticks.jsonl · … .counts.json)> <자료 이름 cal|w31> <출력 json>
판정: 행동 보존 = (src, piece, sil) 집합 · 무음별 첫 응답 index(따라서 응답 여부 · 시각) · 전체 · 성분별 9계수가 정확히 같음.
  수치 품질 = 원 확률 최대 |차| ≤ 1e-12(별도 기록) · 비트 일치율 · 5자리 점수 일치율. 어느 하나로 다른 것을 대신하지 않는다."""
import sys, json, math
EXP, PRE, NAME, OUT = sys.argv[1:5]
def h(x): return None if x is None else float.fromhex(x)
def rows(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
A = rows(f"{EXP}/oracle_{NAME}.jsonl"); B = rows(f"{PRE}.ticks.jsonl")
ka = [(r["src"], r["piece"]) for r in A]; kb = [(r["src"], r["piece"]) for r in B]
res = {"자료": NAME, "조각 집합 같음": ka == kb}
for M in ("F", "G"):
    n = nb = ns = nmask = 0; mx = 0.0; diffs = []; fa = fb = both = same_fire = nsil = 0; ex = []
    for ra, rb in zip(A, B):
        if len(ra["sil"]) != len(rb["sil"]): res["무음 수 다름"] = True; continue
        for j, (sa, sb) in enumerate(zip(ra["sil"], rb["sil"])):
            a, b = sa[M], sb[M]; nsil += 1
            for pa, pb, s5a, s5b in zip(a["p"], b["p"], a["s5"], b["s5"]):
                n += 1; xa, xb = h(pa), h(pb)
                if (xa is None) != (xb is None): continue
                nmask += 1
                if xa is None: nb += 1; ns += 1; continue
                nb += (xa == xb); d = abs(xa - xb); mx = max(mx, d); diffs.append(d); ns += (h(s5a) == h(s5b))
                if h(s5a) != h(s5b) and len(ex) < 5: ex.append({"piece": ra["piece"], "sil": j, "원": pa, "이식": pb, "원 s5": s5a, "이식 s5": s5b})
            same_fire += (a["fire"] == b["fire"]); fa += (a["fire"] >= 0); fb += (b["fire"] >= 0); both += (a["fire"] >= 0 and b["fire"] >= 0)
    diffs.sort(); p99 = diffs[int(0.99 * (len(diffs) - 1))] if diffs else 0.0
    res[M] = {"tick": n, "유한 · NaN 마스크 같음": nmask, "원 확률 비트 같음": nb, "원 확률 최대 |차|": mx, "원 확률 p99 |차|": p99, "≤1e-12": mx <= 1e-12,
              "5자리 점수 같음": ns, "무음": nsil, "첫 응답 index 같음": same_fire, "응답 무음(원 · 이식 · 둘 다)": [fa, fb, both],
              "응답 집합 Jaccard": (both / (fa + fb - both)) if (fa + fb - both) else 1.0, "원 응답 recall": (both / fa) if fa else 1.0, "5자리 점수 다른 예": ex}
CA = json.load(open(f"{EXP}/oracle_counts_fix.json" if NAME == "fix" else f"{EXP}/oracle_counts.json", encoding="utf-8"))[NAME]; CB = json.load(open(f"{PRE}.counts.json", encoding="utf-8"))
for M in ("F", "G"):
    a, b = CA[M], CB[M]; dif = []
    if set(a) != set(b): dif.append(("성분 집합", sorted(set(a) ^ set(b))[:5]))
    for comp in sorted(set(a) & set(b)):
        for k in ("h", "s", "min", "fires", "speech", "hi", "sa1.0", "sa1.5", "sa2.0"):
            va, vb = a[comp][k], b[comp][k]
            if k == "min": va, vb = float.fromhex(va), float.fromhex(vb)
            if va != vb: dif.append((comp, k, va, vb))
    res[M]["9계수 같음(전체 · 성분별)"] = not dif; res[M]["계수 다름"] = dif[:20]; res[M]["성분"] = len(a) - 1; res[M]["전체 계수(원)"] = a["전체"]
ok = res["조각 집합 같음"] and all(res[M]["9계수 같음(전체 · 성분별)"] and res[M]["첫 응답 index 같음"] == res[M]["무음"] and res[M]["유한 · NaN 마스크 같음"] == res[M]["tick"] for M in ("F", "G"))
res["행동 보존"] = ok
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("X1CMP", NAME, "행동 보존" if ok else "행동 다름", json.dumps({M: {k: res[M][k] for k in ("원 확률 비트 같음", "tick", "원 확률 최대 |차|", "5자리 점수 같음", "첫 응답 index 같음", "무음", "9계수 같음(전체 · 성분별)")} for M in ("F", "G")}, ensure_ascii=False))
