"""제안 · 기존 2 의 CPU 부품 비용(층 ① 서버) — T8 글 분류기 · L2 로지스틱 판단층.

- T8: 확인 동결 판의 turnjudge.t8(t8prime_v2.pkl = TfidfVectorizer + LogisticRegression)을 그대로 쓴다.
  글 하나 점수(배치 1)의 지연과 load 전후 RSS 를 잰다.
- L2: 확인 동결 L2_heads.pkl 의 로지스틱을 7열 행 하나로 predict_proba(배치 1) 해서 잰다. 입력 값은 지연과 무관한 합성이다.
- 입력 글은 71517 개발 합본 글을 길이 3구간으로 나눠 고정 seed 로 뽑는다(meas_llm 과 같은 seed · 다른 표본일 수 있음).
- CPU 는 docker --cpus 로 제한하고, 그 값을 기록한다.
사용: python3 -I meas_cpu.py <union_texts.jsonl> <t8.pkl> <L2_heads.pkl> <pkg dir> <out.json> <cpus>
"""
import json, sys, time, random, os, statistics, pickle, importlib, inspect
IN, T8P, L2P, PKG, OUT, CPUS = sys.argv[1:7]
sys.path.insert(0, PKG)
import psutil, numpy as np
proc = psutil.Process()
def rss(): return proc.memory_info().rss / 2**20
def pct(a, p): a = sorted(a); return a[min(len(a) - 1, int(round(p * (len(a) - 1))))]
def stats(a): return {"n": len(a), "µs p50": pct(a, .5), "p95": pct(a, .95), "p99": pct(a, .99), "평균": statistics.mean(a)}

R = [json.loads(l)["text"] for l in open(IN, encoding="utf-8")]
rnd = random.Random(20261116); S = rnd.sample(R, 3000)
S.sort(key=len); B = {"짧음": S[:1000], "중간": S[1000:2000], "긺": S[2000:]}
res = {"cpus": CPUS, "크기 bytes": {"T8 모델(t8prime_v2.pkl)": os.path.getsize(T8P), "L2_heads.pkl": os.path.getsize(L2P)}}

m = importlib.import_module("turnjudge.t8")
cls = [c for _, c in inspect.getmembers(m, inspect.isclass) if c.__module__ == m.__name__ and hasattr(c, "score")][0]
r0 = rss(); t0 = time.perf_counter(); T = cls(T8P); res["T8 load"] = {"초": time.perf_counter() - t0, "RSS 증분 MiB": rss() - r0}
d = pickle.load(open(T8P, "rb")); v = d["vec"]
res["T8 구성"] = {"어휘 수": len(getattr(v, "vocabulary_", {})), "ngram": list(getattr(v, "ngram_range", ())), "analyzer": str(getattr(v, "analyzer", ""))}
for t in S[:100]: T.score(t)
lat = {}
for k, v_ in B.items():
    a = []
    for t in v_:
        s = time.perf_counter_ns(); T.score(t); a.append((time.perf_counter_ns() - s) / 1000)
    lat[k] = dict(stats(a), **{"글 길이 중앙(자)": statistics.median(len(t) for t in v_)})
res["T8 글 하나 점수(배치 1)"] = lat

r0 = rss(); L2 = pickle.load(open(L2P, "rb")); res["L2 load RSS 증분 MiB"] = rss() - r0
def find_lr(o, path="L2"):
    if hasattr(o, "predict_proba"): return [(path, o)]
    out = []
    if isinstance(o, dict):
        for k, x in o.items(): out += find_lr(x, f"{path}.{k}")
    elif isinstance(o, (list, tuple)):
        for i, x in enumerate(o): out += find_lr(x, f"{path}[{i}]")
    return out
heads = find_lr(L2); res["L2 구성"] = [(p, type(h).__name__, int(getattr(h, "n_features_in_", -1))) for p, h in heads]
for p, h in heads[:3]:
    nf = int(getattr(h, "n_features_in_", 7)); x = np.random.default_rng(0).normal(size=(1, nf))
    for _ in range(200): h.predict_proba(x)
    a = []
    for _ in range(2000):
        s = time.perf_counter_ns(); h.predict_proba(x); a.append((time.perf_counter_ns() - s) / 1000)
    res[f"L2 판단 1회 {p}"] = stats(a)
res["RSS 최종 MiB"] = rss()
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("CPUDONE", json.dumps(res, ensure_ascii=False))
