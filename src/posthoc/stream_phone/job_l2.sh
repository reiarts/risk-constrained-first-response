# 사용: sh job_l2.sh   (CPU 4 · 동결 정책 · 재학습 없음 · 묶음 12조각 + 합성 1 · 네 칸 A~D)
# 입력: /srv/phd_exp/phone_raw/ = 폰 산출(out_<i>.f32 · pieces_trace.jsonl = ①회 음성 시각 · out_sched_<i>.f32 · pieces_trace_sched.jsonl = ②회 인과 일정 · out_syn_0.f32 · pieces_trace_syn.jsonl = 합성)
B=/srv/phd_exp; O=$B/posthoc_stream_phone_20261117; [ -f $B/s1_layer2.py ] && mv -f $B/s1_layer2.py $O/
A=$B/confirm_dev/root_c3_71558/art
[ -d $B/phone_raw ] && { rm -rf $O/phone_raw; mv $B/phone_raw $O/phone_raw; }
cp -f $O/phone_raw/pieces_trace_sched.jsonl $O/pieces_trace_sched.jsonl || exit 3
docker run --rm --network none -e PYTHONIOENCODING=utf-8 -v $O:/o --entrypoint python3 phd-vap1-snap:20261104 -I -c "
import json, os, numpy as np, hashlib
B = json.load(open('/o/bundle.json', encoding='utf-8'))['조각']; ALL = {}
def cmp(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64); m = np.isfinite(a) & np.isfinite(b)
    return {'유효': int(m.sum()), 'NaN 위치 불일치': int((np.isfinite(a) != np.isfinite(b)).sum()), '최대차': float(np.abs(a[m] - b[m]).max()) if m.any() else None, '4자리 차': int((np.round(a[m], 4) != np.round(b[m], 4)).sum())}
for run, tag in (('phone1', ''), ('phone', '_sched')):
    os.makedirs('/o/%s' % run, exist_ok=True); H = {}; C = {}
    for i, p in enumerate(B):
        z = np.load('/o/s2s/%s.npz' % p['piece']); nf = len(z['p0']); x = np.fromfile('/o/phone_raw/out%s_%d.f32' % (tag, i), '<f4')
        assert len(x) == 2 * nf, (run, i, len(x), nf)
        np.savez_compressed('/o/%s/%s.npz' % (run, p['piece']), p0=x[:nf], p1=x[nf:], slots=z['slots']); H[i] = hashlib.sha256(x.tobytes()).hexdigest()
        for o in (0, 1): C[p['piece'] + ':p%d' % o] = cmp(z['p%d' % o], x[:nf] if o == 0 else x[nf:])
    json.dump(H, open('/o/%s/out_sha256.json' % run, 'w')); ALL['S2s↔' + run] = C
    print('CONV', run, '최대차', max(v['최대차'] or 0 for v in C.values()), '4자리 차', sum(v['4자리 차'] for v in C.values()), 'NaN 불일치', sum(v['NaN 위치 불일치'] for v in C.values()), '유효', sum(v['유효'] for v in C.values()), flush=True)
R = {}
for i, p in enumerate(B):
    a = np.load('/o/phone1/%s.npz' % p['piece']); b = np.load('/o/phone/%s.npz' % p['piece'])
    for o in (0, 1): R[p['piece'] + ':p%d' % o] = cmp(a['p%d' % o], b['p%d' % o])
ALL['phone1↔phone'] = R; print('CONV 폰 두 실행', '최대차', max(v['최대차'] or 0 for v in R.values()), '4자리 차', sum(v['4자리 차'] for v in R.values()), 'NaN 불일치', sum(v['NaN 위치 불일치'] for v in R.values()), flush=True)
z = np.load('/o/s2s/SYN13.npz'); nf = len(z['p0']); x = np.fromfile('/o/phone_raw/out_syn_0.f32', '<f4'); assert len(x) == 2 * nf, ('syn', len(x), nf)
S = {'p%d' % o: cmp(z['p%d' % o], x[:nf] if o == 0 else x[nf:]) for o in (0, 1)}; ALL['합성 S2s↔폰'] = S; print('CONV 합성', S, flush=True)
json.dump(ALL, open('/o/layer2_values.json', 'w'), ensure_ascii=False, indent=1)
" || exit 3
for c in S2:frame0 S2s:frame0 phone:frame0 phone:done phone1:frame0; do S=${c%%:*}; V=${c##*:}; N=l2_${S}_${V}
docker run --rm --network none --cpus 4 -e PYTHONIOENCODING=utf-8 -e OMP_NUM_THREADS=4 -e FROZEN=/fz -v $B/vap1:/work:ro -v $A/code/pkg:/pkg:ro -v $B/mv/recheck/online:/out:ro -v $O:/o -v $A/confirm/frozen:/fz:ro \
  --entrypoint python3 phd-vap1-snap:20261104 -I /o/s1_layer2.py /out/fx/fdtx_v4.py $S $V /o/$N.pkl > $O/$N.log 2>&1
grep -E "S1L2INFO|S1L2 |S1L2STOP|S1L2DONE|Error|Traceback" $O/$N.log | cut -c1-900
done
