"""(SPEC-LLAMA3B v0.1 · meas_llm_small 에서 모델 · 프롬프트 · 점수식만 Llama-3.2-3B-Instruct 판으로 바꿈 · 나머지 측정 조건 같음)
Llama 3.2 3B 언어 점수 단계 비용 측정(서버) — Llama-3.2-3B-Instruct bf16 · vLLM 0.11.0 · GPU 1장(원 측정 틀은 32B · 2.4B 와 같음).

llama_score 계약을 따른다: 원 Lla-VAP Prompt 2 SYS · 'Speech segment: {글}' · max_tokens=1 · logprobs=20 · 상위 20 안 yes / no 표기 변형 확률의 근사 정규화.
입력은 71517 개발 합본 글(union_texts.jsonl)이다. 확인 자료는 쓰지 않는다.
- 프롬프트 토큰 길이로 짧음(≤p33) · 중간 · 긺(>p67)을 나눠 각 N 개를 고정 seed 로 뽑는다(서로 다른 문자열).
- 주 지연 = llm.generate([한 문장]) 이 끝나 점수(p)를 계산할 수 있는 시각까지의 host 시간(배치 1 · 순차).
  generate 는 완료까지 막히므로 GPU 완료가 포함된다.
- prefix caching 은 끈다(같은 문자열 캐시로 지연을 줄이지 않음 · 공통 시스템 프롬프트 캐시도 없음 = 보수적).
- 참고: 같은 글 전체 한 번에(배치) 처리량.
사용: python3 meas_llm.py <union_texts.jsonl> <out.json> [N=200] [WARM=20]
"""
import json, sys, time, random, math, os, statistics, subprocess
IN, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
WARM = int(sys.argv[4]) if len(sys.argv) > 4 else 20
MODEL, REV = "meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"
SYS = ("You are having a conversation with a user. you will get a speech segment of the user's turn. "
       "If you think the user has finished their turn or it is appropriate for you to take your turn, answer with 'yes'. "
       "If you think the user is not done with their turn, answer with 'no'. Answer with only 'yes' or 'no'.")
def msg(x): return [{"role": "system", "content": SYS}, {"role": "user", "content": f"Speech segment: {x}"}]
def smi():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return {l.split(",")[0].strip(): int(l.split(",")[1]) for l in q.strip().splitlines()}
def pct(a, p): a = sorted(a); return a[min(len(a) - 1, int(round(p * (len(a) - 1))))]

R = [json.loads(l) for l in open(IN, encoding="utf-8")]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
rnd = random.Random(20261116); pool = rnd.sample(R, min(len(R), 20000))
L = [(len(tok.apply_chat_template(msg(r["text"]), add_generation_prompt=True, tokenize=True)), r["text"]) for r in pool]
ls = sorted(x[0] for x in L); q1, q2 = pct(ls, 1 / 3), pct(ls, 2 / 3)
B = {"짧음": [t for n, t in L if n <= q1], "중간": [t for n, t in L if q1 < n <= q2], "긺": [t for n, t in L if n > q2]}
B = {k: rnd.sample(v, min(N, len(v))) for k, v in B.items()}
tl = {k: [len(tok.apply_chat_template(msg(t), add_generation_prompt=True, tokenize=True)) for t in v] for k, v in B.items()}

g0 = smi(); t0 = time.perf_counter()
from vllm import LLM, SamplingParams
llm = LLM(model=MODEL, revision=REV, max_model_len=2048, gpu_memory_utilization=0.85, max_num_seqs=32, max_num_batched_tokens=4096,
          dtype="bfloat16", enable_prefix_caching=False)
t_load = time.perf_counter() - t0; g1 = smi()
sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
def score(o):
    lp = o.outputs[0].logprobs[0]; py = pn = 0.0
    for tk in lp.values():
        t_ = (tk.decoded_token or "").strip().lower()
        if t_ == "yes": py += math.exp(tk.logprob)
        elif t_ == "no": pn += math.exp(tk.logprob)
    return 0.5 if py + pn == 0 else py / (py + pn)

warm = [t for v in B.values() for t in v[:max(1, WARM // 3)]]
for t in warm: llm.chat([msg(t)], sp, use_tqdm=False)
lat = {}; fails = 0
for k, v in B.items():
    a = []
    for t in v[WARM // 3:]:
        s = time.perf_counter()
        try:
            o = llm.chat([msg(t)], sp, use_tqdm=False); p = score(o[0])
            if not (0 <= p <= 1): fails += 1
        except Exception:
            fails += 1; continue
        a.append((time.perf_counter() - s) * 1000)
    lat[k] = {"n": len(a), "프롬프트 토큰 중앙": statistics.median(tl[k]), "ms p50": pct(a, .5), "p95": pct(a, .95), "p99": pct(a, .99), "평균": statistics.mean(a)}
json.dump({"배치1 순차 지연(점수 가용까지)": lat, "실패": fails, "load 초": t_load, "GPU": [g0, g1]}, open(OUT + ".part", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
allt = [t for v in B.values() for t in v]
try:
    s = time.perf_counter(); llm.chat([msg(t) for t in allt], sp, use_tqdm=False); tb = time.perf_counter() - s
except Exception as ex:
    tb = float("nan"); print("BATCHFAIL", repr(ex)[:200], flush=True)
g2 = smi()
res = {"모델": MODEL, "rev": REV, "vLLM": "0.11.0", "GPU": os.environ.get("CUDA_VISIBLE_DEVICES"),
       "가중치 디스크(참고)": "6,434,705,248 B(safetensors · json · tokenizer · 내려받기 합계)", "load 초": t_load,
       "GPU 메모리 MiB(nvidia-smi 전체)": {"load 전": g0, "load 후": g1, "측정 후": g2},
       "주의": "gpu_memory_utilization 0.85 · max_num_seqs 32 · max_num_batched_tokens 4096 · vLLM 은 KV cache 를 미리 예약하므로 load 후 증가분 ≠ 순수 가중치",
       "배치1 순차 지연(점수 가용까지)": lat, "실패": fails, "warmup": len(warm),
       "배치 처리량(참고)": {"글": len(allt), "초": tb, "글/초": (len(allt) / tb) if tb == tb else None},
       "토큰 구간 경계": [q1, q2]}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("LLMDONE", json.dumps(res, ensure_ascii=False))
