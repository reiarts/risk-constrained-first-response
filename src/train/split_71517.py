"""71517 Validation 2인발화 — 화자 연결 성분 단위 분할(진단용 · 확증 아님).

파일명 = talk_set{set}_{collector}_{spkA}_{spkB}_{주제번호}_{하위조각}_{길이초}
  · 같은 쌍·같은 주제의 하위 조각은 같은 날짜의 연속 조각으로 본다(순서 = 주제번호, 하위조각 — 가정, 간격 미상)
화자가 여러 쌍에 나오면 그 쌍들을 한 성분으로 묶어 같은 분할에 넣는다 → 분할 간 화자 겹침 0 을 검사한다.
비율(성분 단위 · 화자 시간 가중 아님): train 0.55 / dev 0.15 / test 0.30 · seed 20261028
⚠ 이 Validation 은 사전 시험(가설 발견)에 이미 썼다 → 여기서의 비교는 진단용 paired 비교이며 확증이 아니다.
출력: t1p/split_71517.json {piece: {split, pair, date, script, sub, comp}}
"""
import collections
import glob
import json
import os
import random
import re

SRC = "/srv/data/aihub_71517/val2/json"
pat = re.compile(r"talk_set(\d+)_(collector\w+?)_(speaker\w+?)_(speaker\w+?)_(\d+)_(\d+)_(\d+)$")
pieces = {}
for f in glob.glob(f"{SRC}/*.json"):
    b = os.path.basename(f)[:-5]
    m = pat.match(b)
    d = json.load(open(f, encoding="utf-8-sig"))
    pieces[b] = {"pair": m.group(3) + "|" + m.group(4), "a": m.group(3), "b": m.group(4),
                 "date": str(d["audio"]["recordDate"]), "script": int(m.group(5)), "sub": int(m.group(6))}
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x


for p in pieces.values():
    parent[find(p["a"])] = find(p["b"])
comps = collections.defaultdict(list)
for k, p in pieces.items():
    p["comp"] = find(p["a"]); comps[p["comp"]].append(k)
keys = sorted(comps)
random.Random(20261028).shuffle(keys)
n = len(keys); cut1, cut2 = int(0.55 * n), int(0.70 * n)
for i, c in enumerate(keys):
    sp = "train" if i < cut1 else ("dev" if i < cut2 else "test")
    for k in comps[c]:
        pieces[k]["split"] = sp
spk = collections.defaultdict(set)
for p in pieces.values():
    spk[p["a"]].add(p["split"]); spk[p["b"]].add(p["split"])
leak = sum(len(v) > 1 for v in spk.values())
cnt = collections.Counter(p["split"] for p in pieces.values())
print("조각", len(pieces), "성분", n, "분할", dict(cnt), "화자", len(spk), "분할 간 겹친 화자", leak)
assert leak == 0
json.dump(pieces, open("t1p/split_71517.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
