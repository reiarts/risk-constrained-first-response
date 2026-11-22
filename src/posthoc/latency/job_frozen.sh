B=/srv/phd_exp; O=$B/posthoc_latency_20261116; mv -f $B/cell_run.py $O/
A=$B/confirm_dev/root_c3_71558/art
for c in orig E0:trace E1:fix0.5; do N=$(echo $c | tr ':.' '__')
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -e FROZEN=/fz -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $O:/o -v $A/confirm/frozen:/fz:ro \
  -v $O/rt_trace_2s.jsonl:/tr.jsonl:ro -v $A/confirm/frozen/models/T8_lr.pkl:/t8.pkl:ro --entrypoint python3 phd-vap1-snap:20261104 \
  -I /o/cell_run.py /out/fx/fdtx_v4.py $c /o/scores_E0.pkl /o/scores_E1.pkl /tr.jsonl /t8.pkl /o/frozen_$N.pkl 2>&1 | grep -E "FROZEN|Error|Traceback" &
done; wait
