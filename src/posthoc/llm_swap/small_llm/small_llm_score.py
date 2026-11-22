# -*- coding: utf-8 -*-
"""small_llm_score(SMALL-LLM-PLAN v0.1) — base12_llm_score 에서 모델만 EXAONE-3.5-2.4B-Instruct(bf16 · 양자화 없음)로 바꾼 사본. 프롬프트 · 점수식 · 검사 그대로.
원 설명: base12_llm_score — 등록 계획의 기존 2 LLM 점수(라벨을 보지 않는 고정 함수 · 합본 고유 글 채점).
점수: 첫 생성 토큰 상위 20 logprob · '예'로 시작 → py · '아'로 시작 → pn · p = py/(py+pn) · 질량 0 이면 p = 0.5(질량 0 표시) · p 5자리 · mass 4자리.
검사: 프롬프트 토큰 > 2048 이면 채점 전 중단(잘림 없음) · 출력 줄 수 = 입력 줄 수 · p 유한 [0,1].
사용(vLLM 0.11.0 컨테이너 · GPU 1장): python3 base12_llm_score.py <union_texts.jsonl> <shard k> <shards n> <out jsonl>
"""
import json, sys, math, time, hashlib, os
IN, K, N, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
MODEL, REV = "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct", "e949c91dec92095908d34e6b560af77dd0c993f8"
SYS = "당신은 대화 분석가입니다. 화자가 방금 자기 차례의 말을 끝내서 상대가 이제 말해도 되는지 판단합니다."
def msg(x): return [{"role": "system", "content": SYS},
                    {"role": "user", "content": f"[화자의 말(음성 인식, 오류 있을 수 있음)]\n{x}\n\n화자가 지금 말을 끝냈습니까? '예' 또는 '아니오'로만 답하세요."}]
R = [json.loads(l) for l in open(IN, encoding="utf-8")]
R = [r for r in R if r["id"] % N == K]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
L = [len(tok.apply_chat_template(msg(r["text"]), add_generation_prompt=True, tokenize=True)) for r in R]
if max(L) > 2048: print("SCOREFAIL 2048 초과", sum(1 for x in L if x > 2048), flush=True); sys.exit(3)
print("TOK", K, len(R), "max", max(L), "합", sum(L), flush=True)
from vllm import LLM, SamplingParams
import os
UTIL = float(os.environ.get("B12_UTIL", "0.88")); MNS = int(os.environ.get("B12_MAXSEQ", "256"))  # 0.88 · 256 에서 RTX 3090 메모리 부족(15,000 글 뒤)이 나면 값을 낮춰 이어서 채점한다
llm = LLM(model=MODEL, revision=REV, max_model_len=2048, gpu_memory_utilization=UTIL, max_num_seqs=MNS, max_num_batched_tokens=int(os.environ.get("B12_MAXTOK", "8192")), dtype="bfloat16", trust_remote_code=True, enable_prefix_caching=False)
sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT, encoding="utf-8"): DONE.add(json.loads(l)["id"])
keep = [k for k, r in enumerate(R) if r["id"] not in DONE]; R = [R[k] for k in keep]; L = [L[k] for k in keep]; N_PREV = len(DONE)
print("RESUME", N_PREV, "이미 채점 · 남은", len(R), flush=True)
t0 = time.time(); n0 = 0; zero = 0
with open(OUT, "a", encoding="utf-8") as fo:
    for b in range(0, len(R), 5000):
        chunk = R[b:b + 5000]
        outs = llm.chat([msg(r["text"]) for r in chunk], sp, use_tqdm=False)
        for r, o, ln in zip(chunk, outs, L[b:b + 5000]):
            lp = o.outputs[0].logprobs[0]; py = pn = 0.0
            for tk in lp.values():
                t_ = (tk.decoded_token or "").strip()
                if t_ and "예".startswith(t_[:1]) and t_.startswith("예"): py += math.exp(tk.logprob)
                elif t_.startswith("아"): pn += math.exp(tk.logprob)
            m = py + pn
            if m == 0: zero += 1
            p = 0.5 if m == 0 else py / m
            assert math.isfinite(p) and 0 <= p <= 1
            fo.write(json.dumps({"id": r["id"], "p": round(p, 5), "mass": round(m, 4), "ntok": ln}, ensure_ascii=False) + "\n")
        fo.flush(); n0 += len(chunk)
        print("PROG", K, n0, "/", len(R), f"{time.time() - t0:.0f}s", f"{n0 / (time.time() - t0):.1f}/s", flush=True)
n_out = sum(1 for _ in open(OUT, encoding="utf-8"))
assert n_out == len(R) + N_PREV, (n_out, len(R), N_PREV)
print("SCOREDONE", K, n_out, "질량0", zero, f"{time.time() - t0:.0f}s", hashlib.sha256(open(OUT, "rb").read()).hexdigest()[:16], flush=True)
