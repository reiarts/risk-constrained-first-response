# -*- coding: utf-8 -*-
"""w71631_split — 71631 Validation 실내(VL_01) 화자 연결 성분 단위 분할(음성 받기 전 · 라벨의 파일 이름·화자 ID·나이·길이만 사용).
사용: python -I w71631_split.py <VL_01 zip> <출력 json>
규칙: 화자 ID 로 연결 성분 → 성분을 "50대 이상 화자가 낀 파일 비율 ≥ 0.5" 로 두 층(노년층 포함 / 미포함) → 층마다 시드 20261110 으로 섞은 순서대로
     탐색용(목표 30 h) · 확인용(목표 50 h) 에 층 비율을 맞춰 채우고 나머지는 남김(예비). 목표는 층 시간 비율로 나눈다. 성분은 쪼개지 않는다."""
import sys, zipfile, json, collections, hashlib
import numpy as np
ZP, OUT = sys.argv[1:3]
def fl(x): return float(str(x).replace(',', ''))
F = []
z = zipfile.ZipFile(ZP)
for n in sorted(z.namelist()):
    if not n.endswith(".json"): continue
    d = json.loads(z.read(n).decode("utf-8-sig"))
    F.append({"f": d["File"]["FileName"], "a": d["Speaker1"]["ID"], "b": d["Speaker2"]["ID"], "h": fl(d["File"]["FileLength"]) / 3600,
              "old": any(s["Age"] in ("50대", "60대 이상") for s in (d["Speaker1"], d["Speaker2"]))})
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for r in F: par[find(r["a"])] = find(r["b"])
comp = collections.defaultdict(list)
for r in F: comp[find(r["a"])].append(r)
C = [{"id": k, "files": sorted(x["f"] for x in v), "h": sum(x["h"] for x in v), "old": np.mean([x["old"] for x in v]) >= 0.5} for k, v in sorted(comp.items())]
rng = np.random.default_rng(20261110); TGT = {"탐색": 30.0, "확인": 50.0}
tot = {s: sum(c["h"] for c in C if c["old"] == s) for s in (True, False)}; allh = sum(tot.values())
out = {"탐색": [], "확인": [], "예비": []}; got = collections.defaultdict(float)
for s in (True, False):
    Cs = [c for c in C if c["old"] == s]; Cs = [Cs[i] for i in rng.permutation(len(Cs))]
    tg = {k: v * tot[s] / allh for k, v in TGT.items()}
    for c in Cs:
        k = next((k for k in ("확인", "탐색") if got[(k, s)] + c["h"] <= tg[k] + 0.5), "예비")
        out[k].append(c); got[(k, s)] += c["h"]
res = {"규칙": __doc__.splitlines()[2:4], "원 라벨 zip": ZP.replace("\\", "/").split("/")[-1], "zip sha256": hashlib.sha256(open(ZP, "rb").read()).hexdigest(),
       "요약": {k: {"성분": len(v), "파일": sum(len(c["files"]) for c in v), "시간": round(sum(c["h"] for c in v), 2), "노년층 포함 성분 시간": round(sum(c["h"] for c in v if c["old"]), 2)} for k, v in out.items()},
       "파일": {k: sorted(f for c in v for f in c["files"]) for k, v in out.items()}}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(json.dumps(res["요약"], ensure_ascii=False))
