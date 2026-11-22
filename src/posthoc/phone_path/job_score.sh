B=/srv/phd_exp; O=$B/posthoc_phone_path_20261117; [ -f $B/score_path.py ] && mv -f $B/score_path.py $O/; A=$B/confirm_dev/root_c3_71558/art; T=$1
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=4 -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $A/confirm/frozen:/fz:ro -v $O:/o -v $B/posthoc_stream_phone_20261117:/s1:ro \
  --entrypoint python3 phd-vap1-snap:20261104 -I /o/score_path.py /out/fx/fdtx_v4.py $T /o/score$T.json > $O/score$T.log 2>&1
tail -4 $O/score$T.log | cut -c1-2500
