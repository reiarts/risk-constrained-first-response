set -e
B=/srv/phd_exp; O=$B/posthoc_cost_20261116/small_llm; U=$B/vap1/base12/union_texts.jsonl
cp -f $B/meas_llm_small.py $O/; cd $O; wc -l scores_union.jsonl scores_rt.jsonl; grep -h SCOREDONE score_union.log score_rt.log | cut -c1-120
rm -f cost_llm_small.json; nohup docker run --rm --gpus '"device=1"' -e CUDA_VISIBLE_DEVICES=0 -e PYTHONIOENCODING=utf-8 -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -v $B/train/hf:/hf -v $U:/in/u.jsonl:ro -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $O:/code:ro -v $O:/o --entrypoint python3 vllm/vllm-openai:v0.11.0 \
  /code/meas_llm_small.py /in/u.jsonl /o/cost_llm_small.json 200 21 > cost_small.log 2>&1 &
echo "cost 시작 $(date +%T)"
