"""S1 ②층 대조 — s1_layer2 결과 5개(l2_<점수>_<공개>.pkl)로 세 층을 나눠 본다.
네 칸: A = S2/frame0 · B = S2s/frame0 · C = phone/frame0 · D = phone/done. 쌍: ① A↔B · ② B↔C · ③ C↔D · 합계 A↔D · 재현 phone1/frame0 ↔ C · 사후 분해 ③a C↔chunk0(단계 단위 · 마스크 대기) · ③b chunk0↔D(폰 계산 시간).
응답 유무 · 시각이 바뀐 무음은 두 쪽 점수 · θ · 선택 프레임 · 응답 시각을 행으로 남긴다.
각 쌍: 정책별 성공 · R1 · R2 · 응답 수 차 · 무음별 응답(같은 tick · tick 바뀜 · 응답↔무응답) · tick 값(같음 · 다름 · NaN 바뀜 · logit 최대차).
사용: python -I s1_l2_cmp.py <pkl 폴더> <out.json>
"""
import sys, pickle, json
import numpy as np
D, OUT = sys.argv[1:3]
R = {k: pickle.load(open(f"{D}/l2_{k}.pkl", "rb")) for k in ("S2_frame0", "S2s_frame0", "phone_frame0", "phone_done", "phone1_frame0", "phone_chunk0")}
PAIRS = [("① A↔B", "S2_frame0", "S2s_frame0"), ("② B↔C", "S2s_frame0", "phone_frame0"), ("③ C↔D", "phone_frame0", "phone_done"), ("합계 A↔D", "S2_frame0", "phone_done"), ("재현 폰1↔C", "phone1_frame0", "phone_frame0"), ("③a C↔단계 준비(사후)", "phone_frame0", "phone_chunk0"), ("③b 단계 준비↔D(사후)", "phone_chunk0", "phone_done")]
res = {"조건": {k: {"info": v["info"], "동결": v["동결"]} for k, v in R.items()}, "쌍": {}}
for nm, a, b in PAIRS:
    A, B = R[a], R[b]; row = {"비교": f"{a} ↔ {b}"}
    ta, tb = A["tick"], B["tick"]; same = diff = nanch = 0; mx = 0.0
    for k in ta:
        x, y = ta[k], tb[k]; fa, fb = np.isfinite(x), np.isfinite(y); nanch += int((fa != fb).sum()); m = fa & fb
        same += int((x[m] == y[m]).sum()); diff += int((x[m] != y[m]).sum())
        if m.any(): mx = max(mx, float(np.abs(x[m] - y[m]).max()))
    row["tick"] = {"같음": same, "다름": diff, "NaN 바뀜": nanch, "logit 최대차": mx}
    for key in ("F", "G", "B"):
        qa, qb = A["동결"][key], B["동결"][key]; fa, fb = A["fire"][key], B["fire"][key]
        ev = row.setdefault("바뀐 사건", [])
        c = {"같은 tick": 0, "tick 바뀜": 0, "응답→무응답": 0, "무응답→응답": 0, "둘 다 무응답": 0}; dt = []
        for k in fa:
            u, v = fa[k], fb[k]
            if u is None and v is None: c["둘 다 무응답"] += 1
            elif u is None: c["무응답→응답"] += 1
            elif v is None: c["응답→무응답"] += 1
            elif abs(u - v) < 1e-9: c["같은 tick"] += 1
            else: c["tick 바뀜"] += 1; dt.append(v - u)
            if not (u is None and v is None) and (u is None or v is None or abs(u - v) >= 1e-9):
                ta_, ja = A["tick_t_j"][k]; tb_, jb = B["tick_t_j"][k]; sa, sb = A["score"][key][k], B["score"][key][k]
                def at(t, tt, jj, ss):
                    if t is None: return None
                    i = int(np.argmin(np.abs(tt - t))); return {"t": float(tt[i]), "점수": None if not np.isfinite(ss[i]) else float(ss[i]), "프레임": int(jj[i])}
                ev.append({"정책": key, "조각": k[0], "무음": k[1], "θ": qa["θ"], "A 응답": at(u, ta_, ja, sa), "B 응답": at(v, tb_, jb, sb),
                           "B 의 A 시각 점수": at(u, tb_, jb, sb), "A 의 B 시각 점수": at(v, ta_, ja, sa)})
        row[key] = {"성공": [qa["sa1.5"], qb["sa1.5"]], "s": qa["s"], "R1 hi": [qa["hi"], qb["hi"]], "h": qa["h"], "R2 말겹침": [qa["speech"], qb["speech"]], "응답": [qa["응답"], qb["응답"]], "무음": c,
                    "바뀐 tick 차(초)": {"n": len(dt), "중앙": float(np.median(dt)) if dt else None, "최소": float(min(dt)) if dt else None, "최대": float(max(dt)) if dt else None}}
    res["쌍"][nm] = row
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for nm, row in res["쌍"].items():
    print(nm, row["비교"], "tick", row["tick"], "바뀐 사건", len(row["바뀐 사건"]))
    for key in ("F", "G", "B"):
        r = row[key]; print("  ", key, "성공", r["성공"], "/", r["s"], "R1", r["R1 hi"], "/", r["h"], "R2", r["R2 말겹침"], "응답", r["응답"], r["무음"], r["바뀐 tick 차(초)"])
