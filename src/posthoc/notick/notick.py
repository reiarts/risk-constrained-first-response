"""판단 시점 기록이 없는 말 넘김 84건의 원인 — 71517 개발 final cal · 사후 개발 진단(PLAN.md 고정 규칙).

입력: F.json 내보내기 단계(x1_export)의 ticks_cal.jsonl(기회 손실 분석 opportunity 와 같은 파일).
대상: shift 가운데 1.5초 안 귀속 tick 이 없고(무 tick), 1.5초 뒤 귀속 tick 만 있는 경우(late_only)를 뺀 사건.
분류(배타 · 위에서부터): 1 다른 사건에 귀속 · 2 무음이 쉼 창과 겹치나 tick 없음 · 3 무음이 쉼 뒤에 시작 · 4 무음이 쉼 전에 끝남 · 5 근처 검출 무음 없음.
사용: python -I notick.py <ticks_cal.jsonl> <out.json> <rows.jsonl>
"""
import collections
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")

DL, EPS = 1.5, 1e-9
SRC, OUT, ROWS = sys.argv[1:4]


def hx(s):
    return float.fromhex(s) if isinstance(s, str) else float(s)


def q(v):
    if not v:
        return None
    v = sorted(v)
    pick = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return {"n": len(v), "q25": round(pick(0.25), 3), "중앙": round(pick(0.5), 3), "q75": round(pick(0.75), 3), "최소": round(v[0], 3), "최대": round(v[-1], 3)}


def gapbin(g):
    return "<0.35" if g < 0.35 else ("0.35~0.7" if g < 0.7 else "≥0.7")


rows, sil_len, first_off, steps = [], [], [], []
for line in open(SRC, encoding="utf-8"):
    P = json.loads(line)
    refs = [(hx(r[0]), hx(r[1]), r[2]) for r in P["refs"]]
    sils = []
    for S in P["sil"]:
        e = hx(S["e"]); ts = [hx(x) for x in S["t"]]
        sils.append({"e": e, "t": ts, "ri": [int(x) for x in S["ri"]], "end": max(ts) if ts else e})
        if ts:
            sil_len.append(max(ts) - e); first_off.append(min(ts) - e)
            steps += [round(b - a, 3) for a, b in zip(ts, ts[1:])]
    per = collections.defaultdict(list)
    for S in sils:
        for t, k in zip(S["t"], S["ri"]):
            if k >= 0:
                per[k].append(t)
    for k, (rt, gap, lab) in enumerate(refs):
        if lab != "shift":
            continue
        T = per.get(k, [])
        tick_15 = any(t - rt < DL for t in T)
        if tick_15:
            continue
        late_only = bool(T)
        sil_near = any(rt - 0.5 <= S["e"] <= rt + DL for S in sils)
        w0, w1 = rt, rt + gap
        inW = [(t, kk) for S in sils for t, kk in zip(S["t"], S["ri"]) if w0 - EPS <= t < w1]
        overlap = [S for S in sils if S["e"] < w1 and S["end"] >= w0]
        after = [S for S in sils if w1 <= S["e"] < rt + DL]
        before = [S for S in sils if rt - 0.5 <= S["end"] < rt]
        cover = any(S["e"] <= rt <= S["end"] for S in sils)
        if late_only:
            c = "0 1.5초 뒤 귀속 tick 만"
        elif inW and all(kk != k for _, kk in inW):
            c = "1 다른 사건에 귀속"
        elif overlap:
            c = "2 무음이 쉼 창과 겹치나 tick 없음"
        elif after:
            c = "3 무음이 쉼 뒤에 시작"
        elif before:
            c = "4 무음이 쉼 전에 끝남"
        else:
            c = "5 근처 검출 무음 없음"
        r = {"piece": P["piece"], "comp": P["comp"], "ref_t": rt, "gap": gap, "sil_near": sil_near, "late_only": late_only, "cls": c, "cover": cover,
             "after_lag": (min(S["e"] for S in after) - w1) if after else None,
             "before_gap": (rt - max(S["end"] for S in before)) if before else None,
             "inW_other": sorted({kk for _, kk in inW}) if inW else []}
        if inW:
            r["other_lab"] = sorted({refs[kk][2] for _, kk in inW if 0 <= kk < len(refs)})
        rows.append(r)

tgt = [r for r in rows if not r["late_only"]]
chk = {"무 tick 전체": len(rows), "1.5초 뒤만": sum(r["late_only"] for r in rows), "대상": len(tgt),
       "대상 중 sil_near": sum(r["sil_near"] for r in tgt), "대상 중 근처 무음 없음": sum(not r["sil_near"] for r in tgt)}
if (chk["무 tick 전체"], chk["1.5초 뒤만"], chk["대상 중 sil_near"], chk["대상 중 근처 무음 없음"]) != (90, 6, 61, 23):
    print("NOTICKSTOP 지난 분석과 수가 다름", chk); sys.exit(2)

out = {"검산": chk, "관측": {"검출 무음 길이(마지막 tick − e)": q(sil_len), "첫 tick − e": q(first_off),
                         "tick 간격 빈도(상위 5)": collections.Counter(steps).most_common(5)}, "분류": {}}
for c in sorted({r["cls"] for r in tgt}):
    R = [r for r in tgt if r["cls"] == c]
    d = {"n": len(R), "sil_near": sum(r["sil_near"] for r in R), "gap": q([r["gap"] for r in R]),
         "gap 구간": dict(collections.Counter(gapbin(r["gap"]) for r in R)), "성분 수": len({r["comp"] for r in R})}
    if c.startswith("1"):
        d["귀속된 사건의 종류"] = dict(collections.Counter(",".join(r.get("other_lab", [])) for r in R))
    if c.startswith("3"):
        d["무음 시작 − 쉼 끝(초)"] = q([r["after_lag"] for r in R])
    if c.startswith("4"):
        d["t₀ − 무음 끝(초)"] = q([r["before_gap"] for r in R])
    if c.startswith("5"):
        d["t₀ 를 덮는 검출 무음"] = sum(r["cover"] for r in R)
    out["분류"][c] = d
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(ROWS, "w", encoding="utf-8") as fo:
    for r in rows:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(out, ensure_ascii=False, indent=1))
