# -*- coding: utf-8 -*-
"""llama_score(SPEC-LLAMA3B v0.1) — small_llm_score(2.4B)에서 모델 · 프롬프트 · 점수식만 바꾼 사본. 입력 글 · 검사 · 엔진 설정은 그대로.
모델: meta-llama/Llama-3.2-3B-Instruct revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 · bf16 · vLLM 0.11.0 · prefix cache 끔 · temperature 0 · max_tokens 1 · logprobs 20.
프롬프트: 원 Lla-VAP 코드(github HarryJeon24/LlaVAP · scripts/baseline_llm_pipeline_prob_ICC.py)의 Prompt 2 시스템 문구 그대로 + 'Speech segment: {글}'(한국어 글 · 번역 없음) ·
  chat template 사용(원 코드는 두 줄 평문 연결 · 차이 명시 · 그 판 template 이 넣는 날짜 줄 그대로).
점수: 첫 생성 위치 상위 20 logprob 중 디코드 문자열 strip · 소문자 == 'yes' 인 토큰 확률 합 py · == 'no' 합 pn · p = py/(py+pn) · 질량 0 → 0.5(표시).
  기록: 상위 20 안 yes 유무 · no 유무(한쪽만 있으면 p 가 0/1 로 포화 · SPEC 의 1% 규칙 판정용).
모드: qa  <글 jsonl> <out json>            : 고정 seed 200글(정답 보지 않음) · 토큰 수 · yes/no 토큰 표현 · 상위 20 포함 비율 · 질량 분포
      run <글 jsonl> <shard k> <shards n> <out jsonl> : 전체 채점(출력 줄 = 입력 줄 · p 유한 [0,1])
사용(vLLM 0.11.0 컨테이너 · GPU 1장 · HF_HUB_OFFLINE=1)
"""
import json, sys, math, time, hashlib, os, random
MODE = sys.argv[1]
MODEL, REV = "meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"
SYS = ("You are having a conversation with a user. you will get a speech segment of the user's turn. "
       "If you think the user has finished their turn or it is appropriate for you to take your turn, answer with 'yes'. "
       "If you think the user is not done with their turn, answer with 'no'. Answer with only 'yes' or 'no'.")
def msg(x): return [{"role": "system", "content": SYS}, {"role": "user", "content": f"Speech segment: {x}"}]
def score(lp):
    py = pn = 0.0; hy = hn = False
    for tk in lp.values():
        t_ = (tk.decoded_token or "").strip().lower()
        if t_ == "yes": py += math.exp(tk.logprob); hy = True
        elif t_ == "no": pn += math.exp(tk.logprob); hn = True
    m = py + pn; p = 0.5 if m == 0 else py / m
    return p, m, hy, hn
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
def ntok(x): return len(tok.apply_chat_template(msg(x), add_generation_prompt=True, tokenize=True))
from vllm import LLM, SamplingParams
def mk_llm():
    return LLM(model=MODEL, revision=REV, max_model_len=2048, gpu_memory_utilization=float(os.environ.get("B12_UTIL", "0.85")), max_num_seqs=int(os.environ.get("B12_MAXSEQ", "256")),
               max_num_batched_tokens=int(os.environ.get("B12_MAXTOK", "8192")), dtype="bfloat16", enable_prefix_caching=False)
sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
if MODE == "qa":
    IN, OUT = sys.argv[2], sys.argv[3]
    R = [json.loads(l) for l in open(IN, encoding="utf-8")]; rnd = random.Random(20261117); S = rnd.sample([r for r in R if r["text"]], 200)
    enc = {w: tok.encode(w, add_special_tokens=False) for w in ("yes", "Yes", " yes", " Yes", "no", "No", " no", " No")}
    L = [ntok(r["text"]) for r in S]; llm = mk_llm(); outs = llm.chat([msg(r["text"]) for r in S], sp, use_tqdm=False)
    st = {"yes·no 둘 다": 0, "yes 만": 0, "no 만": 0, "둘 다 없음": 0}; ms = []; top1 = {}
    for o in outs:
        lp = o.outputs[0].logprobs[0]; p, m, hy, hn = score(lp); ms.append(m)
        st["yes·no 둘 다" if hy and hn else "yes 만" if hy else "no 만" if hn else "둘 다 없음"] += 1
        best = max(lp.values(), key=lambda t: t.logprob); k = repr(best.decoded_token); top1[k] = top1.get(k, 0) + 1
    one = st["yes 만"] + st["no 만"] + st["둘 다 없음"]
    Q = {"모델": MODEL, "revision": REV, "글 수": len(S), "토큰 수 최소 · 최대": [min(L), max(L)], "yes/no 토큰 표현": enc, "상위 20 포함": st,
         "한쪽 이상 상위 20 밖 비율": one / len(S), "SPEC 1% 규칙": "transformers 전체 어휘로 전환" if one / len(S) > 0.01 else "vLLM logprobs=20 유지",
         "질량 최소 · 중앙": [min(ms), sorted(ms)[len(ms) // 2]], "1위 토큰 분포": top1,
         "예시 template(글 '안녕')": tok.apply_chat_template(msg("안녕"), add_generation_prompt=True, tokenize=False)}
    json.dump(Q, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("LLAMAQA", json.dumps({k: Q[k] for k in ("상위 20 포함", "한쪽 이상 상위 20 밖 비율", "SPEC 1% 규칙", "질량 최소 · 중앙", "1위 토큰 분포", "토큰 수 최소 · 최대")}, ensure_ascii=False), flush=True)
    sys.exit(0)
IN, K, N, OUT = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
R = [json.loads(l) for l in open(IN, encoding="utf-8")]; R = [r for r in R if r["id"] % N == K]
L = [ntok(r["text"]) for r in R]
if max(L) > 2048: print("SCOREFAIL 2048 초과", sum(1 for x in L if x > 2048), flush=True); sys.exit(3)
print("TOK", K, len(R), "max", max(L), "합", sum(L), flush=True)
llm = mk_llm(); DONE = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding="utf-8"): DONE.add(json.loads(l)["id"])
keep = [k for k, r in enumerate(R) if r["id"] not in DONE]; R = [R[k] for k in keep]; L = [L[k] for k in keep]; N_PREV = len(DONE)
print("RESUME", N_PREV, "이미 채점 · 남은", len(R), flush=True)
t0 = time.time(); n0 = 0; zero = 0; onesided = 0
with open(OUT, "a", encoding="utf-8") as fo:
    for b in range(0, len(R), 5000):
        chunk = R[b:b + 5000]; outs = llm.chat([msg(r["text"]) for r in chunk], sp, use_tqdm=False)
        for r, o, ln in zip(chunk, outs, L[b:b + 5000]):
            p, m, hy, hn = score(o.outputs[0].logprobs[0])
            if m == 0: zero += 1
            if not (hy and hn): onesided += 1
            assert math.isfinite(p) and 0 <= p <= 1
            fo.write(json.dumps({"id": r["id"], "p": round(p, 5), "mass": round(m, 4), "ntok": ln, "yn": int(hy) * 2 + int(hn)}, ensure_ascii=False) + "\n")
        fo.flush(); n0 += len(chunk)
        print("PROG", K, n0, "/", len(R), f"{time.time() - t0:.0f}s", f"{n0 / (time.time() - t0):.1f}/s", flush=True)
n_out = sum(1 for _ in open(OUT, encoding="utf-8"))
assert n_out == len(R) + N_PREV, (n_out, len(R), N_PREV)
print("SCOREDONE", K, n_out, "질량0", zero, "한쪽만", onesided, f"{time.time() - t0:.0f}s", hashlib.sha256(open(OUT, "rb").read()).hexdigest()[:16], flush=True)
