# 사용: sh job_cell.sh <조건>   (CPU 4 · 백그라운드)
B=/srv/phd_exp; O=$B/posthoc_latency_20261116; [ -f $B/cell_run.py ] && mv -f $B/cell_run.py $O/
A=$B/confirm_dev/root_c3_71558/art; N=$(echo $1 | tr ':.' '__')
nohup docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=4 -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $O:/o \
  -v $O/rt_trace_2s.jsonl:/tr.jsonl:ro -v $A/confirm/frozen/models/T8_lr.pkl:/t8.pkl:ro --entrypoint python3 phd-vap1-snap:20261104 \
  -I /o/cell_run.py /out/fx/fdtx_v4.py $1 /o/scores_E0.pkl /o/scores_E1.pkl /tr.jsonl /t8.pkl /o/cell_$N.pkl > $O/cell_$N.log 2>&1 &
echo "cell $1 시작 $(date +%T)"
