# -*- coding: utf-8 -*-
"""71558 Validation 2인발화 — 확증용 / 예비용 분할(한 번만 만든다).
읽는 것: zip 안 **파일 이름만**(wav·json 내용 미열람 · 모델 미실행).
단위: 화자 연결 성분(같은 화자가 둘 이상의 쌍에 나오면 한 성분으로 묶음 · 확증·예비 사이 화자 누수 0).
층화: 지역(cc 충청 · jl 전라 · jj 제주)별로 성분을 seed 20261105 로 섞어 약 64% 를 확증용, 나머지를 예비용.
출력: h3_71558_split.json(+ .sha256) — 확증용·예비용 성분 목록 · 파일 목록 · 지역별 수.
"""
import zipfile, glob, re, os, json, collections, hashlib
import numpy as np
ROOT = "/srv/data/aihub_71558/139-2.중·노년층 한국어 방언 데이터 (충청도, 전라도, 제주도)/01-1.정식개방데이터/Validation"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "h3_71558_split.json")
assert not os.path.exists(OUT), "분할이 이미 있음(한 번만)"
files = []
for z in sorted(glob.glob(os.path.join(ROOT, "01.*", "*.zip"))):
    for n in zipfile.ZipFile(z).namelist():
        b, e = os.path.splitext(os.path.basename(n))
        if e == ".wav": files.append(b)
files = sorted(set(files)); assert len(files) == 2580
par = {}
def find(x):
    while par.setdefault(x, x) != x: x = par[x]
    return x
def union(a, b): par[find(a)] = find(b)
fs = {}
for f in files:
    m = re.match(r"talk_set1_collector\w+?_(speaker([a-z]+)\d+)_(speaker[a-z]+\d+)_", f); assert m, f
    a, reg, b = m.group(1), m.group(2), m.group(3); union(a, b); fs[f] = (a, b, reg)
comp = collections.defaultdict(list); creg = {}
for f, (a, b, reg) in fs.items():
    c = find(a); comp[c].append(f); creg.setdefault(c, set()).add(reg)
assert all(len(v) == 1 for v in creg.values()), "지역이 섞인 성분"
rng = np.random.default_rng(20261105); conf, resv = [], []
for reg in sorted({next(iter(v)) for v in creg.values()}):
    cs = sorted(c for c in comp if next(iter(creg[c])) == reg); perm = [cs[i] for i in rng.permutation(len(cs))]
    k = int(round(len(cs) * 0.64)); conf += perm[:k]; resv += perm[k:]
def summ(cs):
    fl = sorted(f for c in cs for f in comp[c]); r = collections.Counter(next(iter(creg[c])) for c in cs)
    return {"성분 수": len(cs), "파일 수": len(fl), "지역별 성분": dict(r), "성분": sorted(cs), "파일": fl}
res = {"설명": "71558 Validation 2인발화 분할 · 파일 이름만 사용 · 화자 연결 성분 단위 · 지역 층화 · seed 20261105 · 확증용 먼저 사용 · 예비용은 확증 결과가 문제일 때 3단계 수정 뒤 1회",
       "전체": {"파일": len(files), "성분": len(comp), "화자쌍": len({(a, b) for a, b, _ in fs.values()})},
       "확증용": summ(conf), "예비용": summ(resv), "zip sha256 목록": "h3_71558_zip.sha256"}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
h = hashlib.sha256(open(OUT, "rb").read()).hexdigest(); open(OUT + ".sha256", "w").write(h + "\n")
print("전체", res["전체"]); print("확증용", {k: v for k, v in res["확증용"].items() if k not in ("성분", "파일")}); print("예비용", {k: v for k, v in res["예비용"].items() if k not in ("성분", "파일")}); print("sha", h[:16])
