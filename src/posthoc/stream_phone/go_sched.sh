B=/srv/phd_exp; O=$B/posthoc_stream_phone_20261117; mv -f $B/sched_prep.py $O/; A=$B/confirm_dev/root_c3_71558/art
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $O:/o \
  --entrypoint python3 phd-vap1-snap:20261104 -I /o/sched_prep.py > $O/sched_prep.log 2>&1 || { tail -20 $O/sched_prep.log; exit 3; }
cat $O/sched_prep.log | grep -E "SCHED|SYN"; wc -c $O/bundle_sched.txt $O/bundle_syn.f32
