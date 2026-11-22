B=/srv/phd_exp; O=$B/posthoc_llama3b_20261117; mkdir -p $O; mv -f $B/llama_score.py $O/
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
docker run --rm --gpus '"device=1"' --ipc=host --entrypoint sh -v $B/train/hf:/root/.cache/huggingface -v $B/vap1/base12/union_texts.jsonl:/in/t.jsonl:ro -v $O:/b -e HF_HUB_OFFLINE=1 -e PYTHONIOENCODING=utf-8 \
  vllm/vllm-openai:v0.11.0 -c "python3 /b/llama_score.py qa /in/t.jsonl /b/qa.json" > $O/qa.log 2>&1
grep -E "LLAMAQA|Error|error" $O/qa.log | tail -5 | cut -c1-1500
