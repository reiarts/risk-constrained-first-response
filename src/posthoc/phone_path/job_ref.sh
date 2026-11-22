B=/srv/phd_exp; O=$B/posthoc_phone_path_20261117; [ -f $B/ref_path.py ] && mv -f $B/ref_path.py $O/; A=$B/confirm_dev/root_c3_71558/art
M=${1:-orig}; T=${2:-}
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=4 -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $A/confirm/frozen:/fz:ro -v $O:/o \
  --entrypoint python3 phd-vap1-snap:20261104 -I /o/ref_path.py /out/fx/fdtx_v4.py $M /o/ref_$M$T $T > $O/ref_$M$T.log 2>&1
tail -5 $O/ref_$M$T.log
