# -*- coding: utf-8 -*-
"""birth_probe — 71558 확인 실행 조각(확인 events 의 조각만)의 원 라벨 JSON 에서 화자 birthYear · 녹음일 분포를 본다(예비 조각은 읽지 않음 · 메타만).
같은 화자 쌍이 같은 출생 연도인지 · 1973 이 몰려 있는지 · 녹음 연도 · 원 필드 그대로를 센다. 또 71517 holdout2 사건 기록의 age 분포."""
import json, os, zipfile, glob, collections
O = os.path.expanduser("/srv/phd_exp")
E = [json.loads(l) for l in open(f"{O}/confirm_work/71558-primary-correction-once/35a918536e6ce86a/s/events/events.jsonl", encoding="utf-8")]
need = {e["piece"] for e in E}; by = collections.Counter(); same = 0; tot = 0; rec = collections.Counter(); seen = set(); ex = []
for zp in glob.glob(f"{O}/data_71558/02.라벨링데이터/*.zip"):
    z = zipfile.ZipFile(zp)
    for n in z.namelist():
        b = os.path.basename(n)[:-5] if n.endswith(".json") else None
        if b not in need or b in seen: continue
        seen.add(b); d = json.loads(z.read(n).decode("utf-8-sig")); sp = d.get("speaker", [])
        ys = [s.get("birthYear") for s in sp]; tot += 1; same += int(len(ys) == 2 and ys[0] == ys[1])
        for y in ys: by[y] += 1
        rec[str(d.get("audio", {}).get("recordDate"))[:4]] += 1
        if len(ex) < 3: ex.append({"piece": b, "speaker": sp})
EV = os.path.expanduser("/srv/phd_exp/vap1/h2/events_holdout2.jsonl"); h2 = collections.Counter()
if os.path.exists(EV):
    for l in open(EV, encoding="utf-8"): h2[json.loads(l).get("age")] += 1
print(json.dumps({"확인 조각 수(찾음 / 필요)": [len(seen), len(need)], "두 화자 출생 연도 같음": [same, tot], "출생 연도 상위": by.most_common(12), "녹음 연도": dict(rec),
                  "예시(원 필드)": ex, "71517 holdout2 사건 age 분포(상위)": h2.most_common(12), "holdout2 사건 수": sum(h2.values())}, ensure_ascii=False, indent=1))
