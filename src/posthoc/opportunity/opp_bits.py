"""판단 기회 손실 원인 bit 표 — 71517 개발 final cal(39성분 · 535조각).

입력: F.json 내보내기 단계(x1_export)의 ticks_cal.jsonl(조각별 refs · cont35 무음별 t · e · held · sp · ri · X 6열).
규칙: 등록 시간 규칙 [k=1, m=0.7] · 지연 = tick 시각 − 참조 사건 시각(ref[0]) · 1.5초 안 = 지연 < 1.5(기존 posthoc_d2a_cross ③ 와 같음).
사건 한 행마다 bit 를 남기고, 기존 배타 순서(무 tick → held 만 → 시간 → 비유한 → 적격)를 재현해 검산한다.
반사실(m .35 · held 무시)은 '기회 지지' 수일 뿐 위험을 지킨 성공 회복량이 아니다.
사용: python opp_bits.py <ticks_cal.jsonl> <out.json> <rows.jsonl>
"""
import collections
import json
import math
import sys

M0, DL, EPS = 0.7, 1.5, 1e-9
SRC, OUT, ROWS = sys.argv[1:4]


def hx(s):
    return float.fromhex(s) if isinstance(s, str) else (float("nan") if s is None else float(s))


rows = []
for line in open(SRC, encoding="utf-8"):
    P = json.loads(line)
    refs = [(hx(r[0]), hx(r[1]), r[2]) for r in P["refs"]]
    per = collections.defaultdict(list)            # ref idx → 귀속 tick 들
    sil_e = []
    for S in P["sil"]:
        e = hx(S["e"]); sil_e.append(e)
        for i, k in enumerate(S["ri"]):
            if k < 0:
                continue
            x = [hx(v) for v in S["X"][i]]
            per[k].append({"t": hx(S["t"][i]), "e": e, "held": bool(S["held"][i]), "sp": bool(S["sp"][i]),
                           "fin": all(math.isfinite(v) for v in x), "vap_fin": math.isfinite(x[0]),
                           "txt_fin": all(math.isfinite(v) for v in x[1:])})
    for k, (rt, gap, lab) in enumerate(refs):
        if lab != "shift":
            continue
        T = per.get(k, [])
        w = [z for z in T if z["t"] - rt < DL]
        def ok(z, m=M0, use_held=True):
            return (not (use_held and z["held"])) and z["t"] >= z["e"] + m - EPS and z["fin"]
        el = [z for z in w if ok(z)]
        b = {
            "piece": P["piece"], "comp": P["comp"], "ref_t": rt, "gap": gap,
            "sil_near": any(rt - 0.5 <= e <= rt + DL for e in sil_e),     # 근처에 검출 무음 시작(귀속과 무관)
            "tick_any": bool(T),                                           # 이 사건에 귀속된 tick(시각 무관)
            "tick_15": bool(w),
            "late_only": bool(T) and not w,                                # 귀속 tick 이 1.5초 뒤에만
            "unheld_15": any(not z["held"] for z in w),
            "time_15": any((not z["held"]) and z["t"] >= z["e"] + M0 - EPS for z in w),
            "held_any_15": any(z["held"] for z in w),
            "vap_nf_15": any(not z["vap_fin"] for z in w),
            "txt_nf_15": any(not z["txt_fin"] for z in w),
            "elig": bool(el),
            "first_elig_lat": (min(z["t"] for z in el) - rt) if el else None,
            "first_tick_lat": (min(z["t"] for z in T) - rt) if T else None,
            "cf_m035": any(ok(z, 0.35) for z in w),
            "cf_noheld": any(ok(z, M0, False) for z in w),
            "cf_m035_noheld": any(ok(z, 0.35, False) for z in w),
        }
        # 기존 배타 순서
        if not b["tick_15"]:
            c = "1 무 tick(1.5초 안)"
        elif not b["unheld_15"]:
            c = "2 held 만"
        elif not b["time_15"]:
            c = "3 시간 규칙(e+.7 전)"
        elif not b["elig"]:
            c = "4 특징 비유한"
        else:
            c = "5 적격"
        b["cls"] = c
        rows.append(b)

n = len(rows)
cnt = collections.Counter(r["cls"] for r in rows)
no_tick = [r for r in rows if not r["tick_15"]]
sub1 = collections.Counter(
    ("귀속 tick 이 1.5초 뒤에만" if r["late_only"] else ("근처 무음 검출 있음 · 귀속 tick 없음" if r["sil_near"] else "근처 무음 검출 없음"))
    for r in no_tick)
time_blk = [r for r in rows if r["cls"].startswith("3")]
lat_el = sorted(r["first_elig_lat"] for r in rows if r["elig"])
res = {
    "자료": {"입력": SRC, "shift": n, "조각": len({r["piece"] for r in rows}), "성분": len({r["comp"] for r in rows})},
    "배타 분류(기존 순서)": dict(sorted(cnt.items())),
    "무 tick 세분": dict(sub1),
    "bit 수": {k: sum(bool(r[k]) for r in rows) for k in ("sil_near", "tick_any", "tick_15", "late_only", "unheld_15", "time_15", "held_any_15", "vap_nf_15", "txt_nf_15", "elig")},
    "교차(held 있음 × 시간 충족)": {f"held={a} · time={b}": v for (a, b), v in collections.Counter((r["held_any_15"], r["time_15"]) for r in rows if r["tick_15"]).most_common()},
    "반사실 기회 지지(위험 미반영)": {"현행 적격": sum(r["elig"] for r in rows), "m .35": sum(r["cf_m035"] for r in rows),
                            "held 무시": sum(r["cf_noheld"] for r in rows), "m .35 + held 무시": sum(r["cf_m035_noheld"] for r in rows)},
    "시간 규칙 막힘 사건의 m .35 지지": sum(r["cf_m035"] for r in time_blk),
    "첫 적격 지연(초) 분위": {q: lat_el[int(q * (len(lat_el) - 1))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if lat_el else {},
    "미식별": "VAP frame commit · ASR commit 시각은 이 입력에 없음 → '근처 무음 검출 없음' · '귀속 없음'의 상류 원인은 구분 불가",
}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(ROWS, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps(res, ensure_ascii=False, indent=1))
