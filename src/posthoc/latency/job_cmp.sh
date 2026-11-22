B=/srv/phd_exp; O=$B/posthoc_latency_20261116; mv -f $B/compare_cells.py $O/
A=$B/confirm_dev/root_c3_71558/art
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $O:/o --entrypoint python3 phd-vap1-snap:20261104 \
  -I /o/compare_cells.py /out/fx/fdtx_v4.py /o/compare.json /o/cell_orig.pkl /o/cell_E0_trace.pkl /o/cell_E0_fix1_4.pkl /o/cell_E1_fix0_5.pkl /o/cell_E1_fix0_75.pkl /o/cell_E1_fix1_0.pkl 2>&1 | tail -40
grep -h CELLINFO $O/cell_E*.log | cut -c1-330
