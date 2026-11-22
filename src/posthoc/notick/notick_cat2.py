"""추가 기술(계획 밖 · 결과를 본 뒤) — 분류 2(무음이 쉼 창과 겹치나 tick 없음)에서 첫 tick 이 쉼 끝보다 늦었는지.

분류 2 사건마다 쉼 창 W = [t₀, t₀ + gap) 와 겹치는 검출 무음 가운데 시작이 가장 이른 것을 골라
e − t₀ · 첫 tick − t₀ · 첫 tick − (t₀ + gap) 을 잰다. 판정이 아니라 기술 통계다.
사용: python -I notick_cat2.py <ticks_cal.jsonl> <notick_rows_cal.jsonl> <out.json>
"""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")

SRC, ROWS, OUT = sys.argv[1:4]


def hx(s):
    return float.fromhex(s) if isinstance(s, str) else float(s)


def q(v):
    v = sorted(v)
    pick = lambda p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    return {"n": len(v), "q25": round(pick(0.25), 3), "중앙": round(pick(0.5), 3), "q75": round(pick(0.75), 3), "최소": round(v[0], 3), "최대": round(v[-1], 3)}


want = {}
for l in open(ROWS, encoding="utf-8"):
    r = json.loads(l)
    if r["cls"].startswith("2"):
        want.setdefault(r["piece"], []).append((r["ref_t"], r["gap"]))
e_rel, f_rel, f_after = [], [], []
for line in open(SRC, encoding="utf-8"):
    P = json.loads(line)
    if P["piece"] not in want:
        continue
    sils = [(hx(S["e"]), [hx(x) for x in S["t"]]) for S in P["sil"]]
    for rt, gap in want[P["piece"]]:
        ov = [(e, ts) for e, ts in sils if ts and e < rt + gap and max(ts) >= rt]
        e, ts = min(ov, key=lambda z: z[0])
        e_rel.append(e - rt); f_rel.append(min(ts) - rt); f_after.append(min(ts) - (rt + gap))
out = {"분류 2 사건": len(e_rel), "무음 시작 − t₀": q(e_rel), "첫 tick − t₀": q(f_rel), "첫 tick − 쉼 끝": q(f_after),
       "첫 tick 이 쉼 끝 이후": sum(x >= 0 for x in f_after), "첫 tick 이 t₀ 이전(무음이 더 일찍 시작)": sum(x < 0 for x in f_rel)}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
