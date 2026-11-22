B=/srv/phd_exp; O=$B/posthoc_phone_path_20261117; mkdir -p $O; mv -f $B/prep_path.py $O/; cp -f $B/posthoc_stream_phone_20261117/bundle.json $O/
A=$B/confirm_dev/root_c3_71558/art
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -v $B/vap1:/work:ro -v $B/mv/recheck/online:/out:ro -v $A/confirm/frozen:/fz:ro -v $O:/o \
  --entrypoint python3 phd-vap1-snap:20261104 -I /o/prep_path.py > $O/prep_path.log 2>&1 || { tail -20 $O/prep_path.log; exit 3; }
cat $O/prep_path.log; ls -la $O | head -30
