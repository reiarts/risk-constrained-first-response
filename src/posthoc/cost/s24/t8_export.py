"""T8(t8prime_v2.pkl) → 폰 이식용 이진 파일 + Python 기준 점수(휴대폰 층 ②).

이진 형식(빅엔디언 · Java DataInputStream):
  magic 'T8B1' · int N · double intercept · N × [short 길이 · UTF-8 바이트 · double idf · double coef]
설정은 고정 확인한다: analyzer=char · ngram (2,4) · lowercase · sublinear_tf · norm l2 · use_idf · binary False.
기준 점수는 캐시 없이 vec.transform → predict_proba → clip(1e-4) → logit 으로 계산한다(turnjudge.t8 계약 · 빈 글 0).
입력 글은 71517 개발 합본에서 고정 seed 로 뽑는다(짧음 · 중간 · 긺 각 1,000 · 서로 다른 문자열).
사용: python3 -I t8_export.py <t8.pkl> <union_texts.jsonl> <out t8.bin> <out ref.jsonl>
"""
import json, pickle, random, struct, sys
import numpy as np

PKL, IN, OB, OR = sys.argv[1:5]
d = pickle.load(open(PKL, "rb")); v, m = d["vec"], d["model"]
P = v.get_params()
want = {"analyzer": "char", "ngram_range": (2, 4), "lowercase": True, "sublinear_tf": True, "norm": "l2",
        "use_idf": True, "binary": False, "preprocessor": None, "strip_accents": None}
for k, x in want.items():
    assert P[k] == x, (k, P[k])
assert list(m.classes_) == [0, 1] and m.coef_.shape == (1, len(v.vocabulary_))
inv = sorted(v.vocabulary_.items(), key=lambda kv: kv[1])
with open(OB, "wb") as f:
    f.write(b"T8B1"); f.write(struct.pack(">i", len(inv))); f.write(struct.pack(">d", float(m.intercept_[0])))
    for term, j in inv:
        b = term.encode("utf-8"); f.write(struct.pack(">h", len(b))); f.write(b)
        f.write(struct.pack(">dd", float(v.idf_[j]), float(m.coef_[0, j])))

R = list(dict.fromkeys(json.loads(l)["text"] for l in open(IN, encoding="utf-8")))
rnd = random.Random(20261116); S = rnd.sample(R, 3000); S.sort(key=len)
p = np.clip(m.predict_proba(v.transform(S))[:, 1], 1e-4, 1 - 1e-4); z = np.log(p / (1 - p))
with open(OR, "w", encoding="utf-8") as f:
    for i, (t, s) in enumerate(zip(S, z)):
        f.write(json.dumps({"b": ("짧음", "중간", "긺")[i // 1000], "t": t, "s": float(s).hex()}, ensure_ascii=False) + "\n")
print("T8EXPORT", len(inv), float(m.intercept_[0]))
