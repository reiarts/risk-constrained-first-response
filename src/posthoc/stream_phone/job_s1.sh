# 사용: sh job_s1.sh <조건...>   (CPU 4 · 동결 정책 · 재학습 없음)
B=/srv/phd_exp; O=$B/posthoc_stream_phone_20261117; [ -f $B/s1_replay.py ] && mv -f $B/s1_replay.py $O/; [ -f $B/rt4_trace.jsonl ] && mv -f $B/rt4_trace.jsonl $O/
A=$B/confirm_dev/root_c3_71558/art   # trace 가 없으면 S:trace 는 s1_replay 가 멈춘다(0 처리로 대체하지 않음)
for c in "$@"; do N=$(echo $c | tr ':.' '__')
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=4 -e FROZEN=/fz -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $O:/o -v $A/confirm/frozen:/fz:ro \
  --entrypoint python3 phd-vap1-snap:20261104 -I /o/s1_replay.py /out/fx/fdtx_v4.py $c /o/rt4_trace.jsonl /o/s1_$N.pkl > $O/s1_$N.log 2>&1
grep -E "S1INFO|S1FROZEN|S1STOP|S1DONE|Error|Traceback" $O/s1_$N.log | cut -c1-600; tail -3 $O/s1_$N.log | grep -i error
done
