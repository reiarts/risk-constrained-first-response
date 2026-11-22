# 사용: sh job_gen.sh <W> <격자> <이름> [제한]   (GPU1)
set -e
B=/srv/phd_exp; O=$B/posthoc_latency_20261116; mkdir -p $O; [ -f $B/gen_scores.py ] && mv -f $B/gen_scores.py $O/
A=$B/confirm_dev/root_c3_71558/art/code/pkg
docker run --rm --gpus '"device=1"' --cpus 4 -e PYTHONIOENCODING=utf-8 -e HOME=/tmp -v $B/vap1:/work:ro -v $A:/pkg:ro -v $B/mv/recheck/online:/online:ro -v $O:/o \
  --entrypoint python3 phd-vap1-snap:20261104 /o/gen_scores.py $1 $2 /o/scores_$3.pkl $4 > $O/gen_$3.log 2>&1 || { tail -20 $O/gen_$3.log; exit 3; }
grep -E "GENDONE" $O/gen_$3.log
