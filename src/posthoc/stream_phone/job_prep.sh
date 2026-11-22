set -e
B=/srv/phd_exp; O=$B/posthoc_stream_phone_20261117; mv -f $B/prep_bundle.py $O/
A=$B/confirm_dev/root_c3_71558/art
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $O:/o \
  --entrypoint python3 phd-vap1-snap:20261104 -I /o/prep_bundle.py > $O/prep_bundle.log 2>&1 || { tail -30 $O/prep_bundle.log; exit 3; }
grep -E "BUNDLE|PREPDONE" $O/prep_bundle.log; ls -la $O/bundle_in.f32; python3 -c "
import json;b=json.load(open('$O/bundle.json'));[print(p['src'],round(p['dur'],1),p['piece']) for p in b['조각']]"
