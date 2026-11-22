set -e
B=/srv/phd_exp; O=$B/posthoc_llama3b_20261117
cat > $O/run.sh <<'R'
set -e
B=/srv/phd_exp; O=$B/posthoc_llama3b_20261117
for pair in "union:$B/vap1/base12/union_texts.jsonl" "rt:$B/l2_rt/new_texts.jsonl"; do
  nm=${pair%%:*}; f=${pair#*:}
  docker run --rm --gpus '"device=1"' --ipc=host --entrypoint sh -v $B/train/hf:/root/.cache/huggingface -v $f:/in/t.jsonl:ro -v $O:/b -e HF_HUB_OFFLINE=1 -e PYTHONIOENCODING=utf-8 \
    -e B12_UTIL=0.85 -e B12_MAXSEQ=256 -e B12_MAXTOK=8192 vllm/vllm-openai:v0.11.0 -c "python3 /b/llama_score.py run /in/t.jsonl 0 1 /b/scores_${nm}.jsonl" > $O/score_${nm}.log 2>&1 || { echo "FAIL $nm" >> $O/status.txt; exit 4; }
  echo "DONE $nm $(date +%T)" >> $O/status.txt
done
echo ALLDONE >> $O/status.txt
R
cd $O; rm -f status.txt; nohup sh run.sh > run.log 2>&1 &
echo "점수 시작 $(date +%T)"
# 재현 점검: 2.4B 저장 점수로 l2_fold_small 을 같은 사본으로 다시 돌려 저장 집계와 대조(CPU 2)
S=$B/posthoc_cost_20261116/small_llm; R2=$B/mv/recheck/online
mkdir -p $O/repro; cp -f $S/l2_fold_small.py $O/
nohup docker run --rm --entrypoint sh -v $B/vap1:/work:ro -v $B/pkg:/pkg:ro -v $R2:/out:ro -v $B/st_run:/st:ro -v $B/l2_rt:/l2:ro -v $S:/s:ro -v $O:/o \
  -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=2 -e L2F_SC=/s/scores_union.jsonl,/s/scores_rt.jsonl -e L2F_OUT=/o/repro --cpus 2 phd-vap1-snap:20261104 \
  -c "python3 -I /o/l2_fold_small.py run" > $O/repro.log 2>&1 &
echo "재현 시작 $(date +%T)"
