"""h2_t8prime — T8′: 글 차례 판별기 학습. manifest 의 fit_pool 허용 목록(9,292 조각)으로 학습 조각을 명시 제한하고 집합 일치를 assert 한다.
  화자 필터는 이중 확인으로 둔다: ① Validation 화자가 나오는 조각 ② **평가 204 성분(final 89 + cal 31 + holdout2 84)의 화자 430명이 나오는 조각** 이 허용 목록 안에 없어야 한다(manifest).
  학습 사건(글만): 어절 끝 t 에서 다음 어절(누구든)까지 ≥ 0.35초 · 정답 = 다음 어절 화자 같으면 hold(0) / 다르면 shift(1) · 입력 = 그 화자의 마지막 ≤ 8어절(시각 ≤ t · 20초 안 · dialect>pronunciation>standard · 문장부호 제거).
  모델: 글자 2~4그램 TF-IDF(min_df 3 · 최대 200,000 · sublinear_tf) + LogisticRegression(C=1 · saga · max_iter 2000). 어휘/IDF 는 학습 조각만으로(제외 적용).
  출력: pkl {"vec", "model"} + 학습 기록 json(조각 수 · 제외 수 · 사건 수 · shift 비율 · 제외 화자 수 · 해시).
사용(phd-vap1 · CPU): python3 h2_t8prime.py <Training json 루트> <val2 json 루트> <manifest.json> <출력 pkl>
"""
import glob
import hashlib
import json
import os
import pickle
import re
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

JS, VJ, MAN, OUT = sys.argv[1:5]
clean = lambda s: re.sub(r"[^\w\s]", "", s, flags=re.UNICODE).strip()


def sec(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


man = json.load(open(MAN, encoding="utf-8"))
val_spk = {s for p in glob.glob(f"{VJ}/*.json") for s in re.findall(r"speaker[a-z]{2}\d+", os.path.basename(p))}
ex_spk = set(man["T8′ 제외"]["화자"])
ALLOW = set(man["fit_pool(T8′ 학습)"]["files"])  # manifest 허용 목록(fit_pool 9,292)으로 명시 제한 · 화자 필터는 이중 확인으로만
X, Y = [], []; n_piece = n_skip_val = n_skip_ex = n_skip_allow = 0; t0 = time.time(); used = []
names = sorted(glob.glob(f"{JS}/*.json"))
for p in names:
    base = os.path.basename(p)[:-5]
    if base not in ALLOW:
        n_skip_allow += 1; continue
    sp = set(re.findall(r"speaker[a-z]{2}\d+", base))
    assert not (sp & val_spk), ("허용 목록 안에 Val 화자", base)
    assert not (sp & ex_spk), ("허용 목록 안에 제외 화자", base)
    d = json.load(open(p, encoding="utf-8-sig")); n_piece += 1; used.append(base)
    segs = d["transcription"]["segments"]; words = []
    for s in d["transcription"]["sentences"]:
        a0, b0 = sec(s["startTime"]), sec(s["endTime"])
        ww = [x for x in segs if a0 - .01 <= sec(x["startTime"]) and sec(x["endTime"]) <= b0 + .01]
        for x in ww:
            words.append((sec(x["startTime"]), sec(x["endTime"]), s["speakerId"], x.get("dialect") or x.get("pronunciation") or x.get("standard") or ""))
    words.sort()
    for k in range(len(words) - 1):
        a0, b0, spk, _ = words[k]; nx = words[k + 1]
        if nx[0] - b0 < .35:
            continue
        hist = [w[3] for w in words[:k + 1] if w[2] == spk and w[1] <= b0 + 1e-6 and w[1] >= b0 - 20]
        X.append(clean(" ".join(hist[-8:]))); Y.append(int(nx[2] != spk))
assert set(used) == ALLOW, ("학습 파일 집합 ≠ 허용 목록", len(set(used)), len(ALLOW), sorted(ALLOW - set(used))[:5], sorted(set(used) - ALLOW)[:5])
log = {"Training json 전체": len(names), "학습 조각": n_piece, "허용 목록(fit_pool)": len(ALLOW), "허용 밖(뺀 조각)": n_skip_allow, "학습 파일 집합 = 허용 목록": True, "학습 파일 목록 sha256": hashlib.sha256("\n".join(sorted(used)).encode()).hexdigest(), "제외 화자 수(manifest)": len(ex_spk),
       "사건": len(Y), "shift 비율": round(float(np.mean(Y)), 4), "manifest sha256": hashlib.sha256(open(MAN, "rb").read()).hexdigest()}
print(json.dumps(log, ensure_ascii=False), flush=True)
vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=200000, sublinear_tf=True)
Xv = vec.fit_transform(X); log["어휘 크기"] = int(Xv.shape[1])
T8 = LogisticRegression(C=1, solver="saga", max_iter=2000).fit(Xv, Y)
log["학습 초"] = round(time.time() - t0, 1); log["n_iter"] = int(T8.n_iter_[0]) if hasattr(T8, "n_iter_") else None
pickle.dump({"vec": vec, "model": T8}, open(OUT, "wb"))
log["pkl sha256"] = hashlib.sha256(open(OUT, "rb").read()).hexdigest(); log["script sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
json.dump(log, open(OUT + ".log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(log, ensure_ascii=False, indent=1)); print("H2T8DONE", flush=True)
