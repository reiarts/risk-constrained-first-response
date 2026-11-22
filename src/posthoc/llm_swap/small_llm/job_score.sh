set -e
B=/srv/phd_exp; O=$B/posthoc_cost_20261116/small_llm; mkdir -p $O; cp $B/small_llm_score.py $O/
cd $O; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > gpu_before.txt
cat > run.sh <<'R'
set -e
B=/srv/phd_exp; O=$B/posthoc_cost_20261116/small_llm
for pair in "union:$B/vap1/base12/union_texts.jsonl" "rt:$B/l2_rt/new_texts.jsonl"; do
  nm=${pair%%:*}; f=${pair#*:}
  docker run --rm --gpus '"device=1"' --ipc=host --entrypoint sh -v $B/train/hf:/root/.cache/huggingface -v $f:/in/t.jsonl:ro -v $O:/b -e HF_HUB_OFFLINE=1 \
    -e B12_UTIL=0.85 -e B12_MAXSEQ=256 -e B12_MAXTOK=8192 vllm/vllm-openai:v0.11.0 -c "python3 /b/small_llm_score.py /in/t.jsonl 0 1 /b/scores_${nm}.jsonl" > $O/score_${nm}.log 2>&1 || { echo "FAIL $nm" >> $O/status.txt; exit 4; }
  echo "DONE $nm $(date +%T)" >> $O/status.txt
done
echo ALLDONE >> $O/status.txt
R
rm -f status.txt; nohup sh run.sh > run.log 2>&1 &
echo "시작 $(date +%T)"
