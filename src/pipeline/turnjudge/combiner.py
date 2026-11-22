# -*- coding: utf-8 -*-
"""turnjudge.combiner — 결합기 F6p′(정책 시점 학습 계약의 단독 soft FDT · 깊이 6 · 리프 16 · hard 분할 0).

입력 6 = [logit_s, logit_t8, conf, text_age, log_words, proc_age]
  logit_s = logit(clip(s, 1e-4, 1−1e-4)) · s = 적응 VAP p_now(상대 채널) **소수 4자리 반올림 값**(연구 스트림 규약)
출력 = clip(P(받음), 1e-6, 1−1e-6) 을 **소수 5자리로 반올림**(θ 는 5자리 점수 위에서 cal 로 골랐다 · 반올림을 빼면 θ 경계에서 결정이 달라질 수 있다).
모델 파일: gen_v2.pkl(sha256 d9e4cfdc…)["F6p"]["fdt"] (fuzzydtree · GitHub 36f983e).
"""
import pickle

import numpy as np

F6 = ["logit_s", "logit_t8", "conf", "text_age", "log_words", "proc_age"]
P_ROUND, S_ROUND = 5, 4


def logit_s(s):
    p = min(max(float(s), 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def _mu_left(x, th, mg):
    if mg < 1e-12:
        return 1.0 if x <= th else 0.0
    z = (x - th) / mg
    return 1.0 if z <= -1 else (1 - .5 * (z + 1) ** 2 if z <= 0 else (.5 * (z - 1) ** 2 if z < 1 else 0.0))


class Combiner:
    def __init__(self, path, arm="F6p"):
        heads = pickle.load(open(path, "rb"))
        self.clf = heads[arm]["fdt"]
        self.j1 = list(self.clf.classes_).index(1)
        self._leaves = None

    def p_batch(self, X):
        """X: (n, 6) → 5자리 반올림 확률(np.ndarray)."""
        P = self.clf.predict_proba(np.asarray(X, dtype=float))[:, self.j1]
        return np.round(np.clip(P, 1e-6, 1 - 1e-6), P_ROUND)

    def p(self, x6):
        return float(self.p_batch(np.asarray(x6, dtype=float)[None, :])[0])

    def explain(self, x6, top=3):
        """리프 소속 가중 상위(가중치 · 리프 P(받음) · 경로). soft 리프는 배타 규칙이 아니고 출력은 가중 합성이다."""
        if self._leaves is None:
            leaves, st = [], [(self.clf.tree_, [])]
            while st:
                nd, path = st.pop()
                if nd.is_leaf:
                    leaves.append((nd, path)); continue
                st.append((nd.right, path + [(int(nd.feature), float(nd.threshold), float(nd.margin), "R", bool(nd.nan_go_left))]))
                st.append((nd.left, path + [(int(nd.feature), float(nd.threshold), float(nd.margin), "L", bool(nd.nan_go_left))]))
            self._leaves = leaves
        P = np.asarray(self.clf.leaf_probs_)[:, self.j1]; w = np.zeros(len(self._leaves))
        for i, (_, path) in enumerate(self._leaves):
            v = 1.0
            for f, th, mg, d, ngl in path:
                m = (1.0 if ngl else 0.0) if np.isnan(x6[f]) else _mu_left(x6[f], th, mg); v *= m if d == "L" else 1 - m
            w[i] = v
        w = w / max(w.sum(), 1e-15)
        return [{"leaf": int(i), "가중치": round(float(w[i]), 4), "P": round(float(P[i]), 4),
                 "경로": " → ".join(f"{F6[f]} {'≤' if d == 'L' else '>'} {th:.3g}(±{mg:.2g})" for f, th, mg, d, _ in self._leaves[i][1])}
                for i in np.argsort(-w)[:top] if w[i] > 1e-6]
