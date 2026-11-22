B=/srv/phd_exp; O=$B/posthoc_llama3b_20261117; R=$B/mv/recheck/online; S=$B/st_run; [ -f $B/meas_llm_llama.py ] && mv -f $B/meas_llm_llama.py $O/
nohup docker run --rm --entrypoint sh -v $B/vap1:/work:ro -v $B/pkg:/pkg:ro -v $R:/out:ro -v $S:/st:ro -v $B/l2_rt:/l2:ro -v $O:/o \
  -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=2 -e L2F_SC=/o/scores_union.jsonl,/o/scores_rt.jsonl -e L2F_OUT=/o/l2f_llama --cpus 2 phd-vap1-snap:20261104 \
  -c "python3 -I /o/l2_fold_small.py run" > $O/l2f_llama.log 2>&1 &
U=$B/vap1/base12/union_texts.jsonl
nohup docker run --rm --gpus '"device=1"' -e CUDA_VISIBLE_DEVICES=0 -e PYTHONIOENCODING=utf-8 -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -v $B/train/hf:/hf -v $U:/in/u.jsonl:ro -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $O:/code:ro -v $O:/o --entrypoint python3 vllm/vllm-openai:v0.11.0 \
  /code/meas_llm_llama.py /in/u.jsonl /o/cost_llm_llama.json 200 21 > $O/cost_llama.log 2>&1 &
echo "시작 $(date +%T)"
