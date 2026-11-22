# -*- coding: utf-8 -*-
"""turnjudge.t8 — 글 차례 판별기 T8′ v2(글자 2~4그램 TF-IDF + 로지스틱) 점수.

계약(연구 `h2_gen.t8_scores` 그대로): 빈 글("") → 0.0 · 그 밖 → logit(clip(P(끝남), 1e-4, 1−1e-4)).
모델 파일: t8prime_v2.pkl(sha256 1706a5d8…) = {"vec": TfidfVectorizer, "model": LogisticRegression}.
"""
import pickle

import numpy as np


def _lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class T8Scorer:
    def __init__(self, path):
        d = pickle.load(open(path, "rb"))
        self.vec, self.model = d["vec"], d["model"]
        self._cache = {}

    def score(self, text):
        """글 하나의 logit 점수(같은 글은 캐시)."""
        if not text:
            return 0.0
        v = self._cache.get(text)
        if v is None:
            v = float(_lg(self.model.predict_proba(self.vec.transform([text]))[:, 1])[0])
            if len(self._cache) > 50000:
                self._cache.clear()
            self._cache[text] = v
        return v

    def score_batch(self, texts):
        """여러 글(자가시험·재생용). 빈 글은 0."""
        out = np.zeros(len(texts))
        idx = [i for i, s in enumerate(texts) if s]
        if idx:
            out[idx] = _lg(self.model.predict_proba(self.vec.transform([texts[i] for i in idx]))[:, 1])
        return out
