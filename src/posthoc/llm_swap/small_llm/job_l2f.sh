# 사용: sh job_l2f.sh 32b | small   (CPU 2 · 백그라운드)
set -e
B=/srv/phd_exp; O=$B/posthoc_cost_20261116/small_llm; R=$B/mv/recheck/online; S=$B/st_run; cp -f $B/l2_fold_small.py $O/ 2>/dev/null || true
if [ "$1" = "32b" ]; then SC=/work/base12/scores_all.jsonl,/l2/scores_rt.jsonl; else SC=/o/scores_union.jsonl,/o/scores_rt.jsonl; fi
nohup docker run --rm --entrypoint sh -v $B/vap1:/work:ro -v $B/pkg:/pkg:ro -v $R:/out:ro -v $S:/st:ro -v $B/l2_rt:/l2:ro -v $O:/o \
  -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=2 -e L2F_SC=$SC -e L2F_OUT=/o/l2f_$1 --cpus 2 phd-vap1-snap:20261104 \
  -c "python3 -I /o/l2_fold_small.py run" > $O/l2f_$1.log 2>&1 &
echo "l2f $1 시작 $(date +%T)"
