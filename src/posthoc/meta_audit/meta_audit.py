# -*- coding: utf-8 -*-
"""meta_audit — 연령 점검: 자료 메타데이터 집계(메타데이터만 · 모델 · 정답 계산 없음).
대상: ① 71517 개발 실시간 평가 조각(cal ds.jsonl + holdout2 h2run/ds.jsonl · 라벨 JSON speaker · audio.recordDate · script.domain)
      ② 71558 확인 실행 조각(확인 실행 events.jsonl 의 조각 · 화자 · age · 사건 라벨 — 확인에 실제로 쓴 사건만 · 예비 18h 는 읽지 않음).
나이 = 녹음 연도 − 출생 연도(71517) · 71558 은 확인 파이프라인이 기록한 age 그대로. 결측 · 비정상(<10 · >110)은 따로 센다.
출력: 화자 단위 · 사건(shift / hold) 가중 · 조각 단위 분포 · 성별 · 지역 · 건강 상태 · 주제 · 녹음 연도.
"""
import json, os, collections, glob
import numpy as np
O = os.path.expanduser("/srv/phd_exp"); W = f"{O}/vap1"; ON = f"{O}/mv/recheck/online"
def q(a):
    a = np.asarray([x for x in a if x is not None], float)
    if not len(a): return None
    return {"n": int(len(a)), "최소": float(a.min()), "p25": float(np.percentile(a, 25)), "중앙": float(np.median(a)), "p75": float(np.percentile(a, 75)), "최대": float(a.max()),
            "≥60": int((a >= 60).sum()), "≥65": int((a >= 65).sum()), "50~59": int(((a >= 50) & (a < 60)).sum()), "<50": int((a < 50).sum())}
R = {}
# ① 71517
spk = {}; pieces = []; dom = collections.Counter(); yrs = collections.Counter(); miss = collections.Counter()
for run, jdir in (("cal", f"{W}/h2/root/val2_train/json"), ("h2run", f"{W}/h2/root/val2/json")):
    for l in open(f"{ON}/{run}/ds.jsonl", encoding="utf-8"):
        pc = json.loads(l)["piece"]; p = f"{jdir}/{pc}.json"
        if not os.path.exists(p): miss["라벨 JSON 없음"] += 1; continue
        d = json.load(open(p, encoding="utf-8-sig")); rd = str(d.get("audio", {}).get("recordDate") or ""); ry = int(rd[:4]) if rd[:4].isdigit() else None
        yrs[ry] += 1; dom[(d.get("script") or {}).get("domain")] += 1; ages = []
        for s in d.get("speaker", []):
            by = s.get("birthYear"); age = (ry - int(by)) if (ry and by) else None
            if age is not None and not (10 <= age <= 110): miss["나이 비정상"] += 1; age = None
            if age is None: miss["나이 결측"] += 1
            spk[s["speakerId"]] = {"age": age, "g": s.get("gender"), "prov": s.get("residenceProvince"), "health": s.get("healthCondition")}; ages.append(age)
        pieces.append({"src": run, "piece": pc, "ages": ages})
A = [v["age"] for v in spk.values()]
R["71517 개발(cal + holdout2)"] = {"조각": len(pieces), "화자": len(spk), "화자 나이": q(A), "성별": dict(collections.Counter(v["g"] for v in spk.values())),
    "지역": dict(collections.Counter(v["prov"] for v in spk.values())), "건강 상태 코드": dict(collections.Counter(str(v["health"]) for v in spk.values())),
    "녹음 연도": {str(k): v for k, v in yrs.items()}, "주제(상위 10)": dict(dom.most_common(10)), "결측 · 비정상": dict(miss),
    "조각의 두 화자 모두 ≥60": sum(1 for p in pieces if p["ages"] and all(a is not None and a >= 60 for a in p["ages"])),
    "조각의 화자 중 하나라도 <60": sum(1 for p in pieces if any(a is not None and a < 60 for a in p["ages"]))}
# 사건 가중(71517 · cal / holdout2 참조 사건 · 첫 화자 = 사건 화자 정보가 없으면 조각 화자 평균 대신 '조각 최소 나이' 로 보수적 표시)
EVP = {"cal": f"{W}/h2/events_cal.jsonl", "h2run": f"{W}/h2/events_holdout2.jsonl"}; ev_age = collections.defaultdict(list); keys = set()
pset = {p["piece"] for p in pieces}
for k, path in EVP.items():
    if not os.path.exists(path): continue
    for l in open(path, encoding="utf-8"):
        e = json.loads(l)
        if e["piece"] not in pset: continue
        keys |= set(e.keys()); a = e.get("age")
        if a is None and e.get("spk") in spk: a = spk[e["spk"]]["age"]
        ev_age[e["label"]].append(a)
R["71517 개발 사건 가중"] = {lab: q(v) for lab, v in ev_age.items()}; R["71517 사건 칸"] = sorted(keys)
# ② 71558 확인(확인에 실제로 쓴 사건)
E = [json.loads(l) for l in open(f"{O}/confirm_work/71558-primary-correction-once/35a918536e6ce86a/s/events/events.jsonl", encoding="utf-8")]
sp2 = {}; pc2 = collections.defaultdict(set); lab2 = collections.defaultdict(list); split = collections.Counter(e.get("split") for e in E)
for e in E: sp2[e["spk"]] = e.get("age"); pc2[e["piece"]].add(e["spk"]); lab2[e["label"]].append(e.get("age"))
prov2 = collections.Counter(pc.split("_")[2][len("collector"):len("collector") + 2] for pc in pc2)
R["71558 확인"] = {"split": dict(split), "조각": len(pc2), "사건 화자": len(sp2), "화자 나이": q(list(sp2.values())), "사건 가중": {lab: q(v) for lab, v in lab2.items()},
    "조각 지역(파일명 collector 앞 두 글자)": dict(prov2), "나이 결측 사건": sum(1 for e in E if e.get("age") is None)}
json.dump(R, open(f"{O}/posthoc_meta_audit_20261117/meta_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
