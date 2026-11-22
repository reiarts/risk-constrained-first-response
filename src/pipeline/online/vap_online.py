# -*- coding: utf-8 -*-
"""vap_online — slot 마스크(확정 라벨 · first-decision)로 연구 창 배정(20초 창 · 10초 이동 · 뒤 10초 사용 · 첫 창 전부) 그대로 두 채널 순서의 프레임 p_now[상대] 를 계산.
  QA-V(prefix 불변) 통과를 전제로 창을 한 번에 계산해 prefix 값을 꺼낸다(오프라인 최적화 · 가용 시각은 실행기가 a_s(f) 로 따로 계산).
  순서 0 = [slot1, slot2] · 순서 1 = [slot2, slot1] · 값은 4자리 반올림 전 float32 로 저장(실행기에서 4자리).
  조건: S2 = diar_stream 활동 · S1 = 오프라인 화자 분리(F) 구간을 10ms 프레임으로 + 같은 조각의 S2 청크 일정(상태·slot·commit 용).
  마스크: S2 = 확정 프레임 구간 · S1 = 원 F 구간(양자화 전 · 기준 S0 와 같은 마스크 내용 · ±0.05).
  경로(환경 변수 · QA 조각용): ON_WAV(기본 /work/train71517/wav) · ON_FDIAR(기본 /work/h2/diar_holdout2.json).
  계산 규약 = QA-V 와 같은 기기·정밀도·batch(CPU float32 · 창 하나씩 · 8스레드). GPU(TF32)·16창 묶음은 10⁻⁴ 급 차를 내 prefix 불변이 깨진다.
사용(phd-vap1-snap · CPU): python3 vap_online.py /work /pkg <S1|S2> <diar_stream jsonl> <조각 목록 json> <출력 npz 폴더> [cpu]
"""
import json, os, sys, time, hashlib
import numpy as np, soundfile as sf, torch
W, PKG, COND, DS, LIST, OUTD = sys.argv[1:7]; DEV = sys.argv[7] if len(sys.argv) > 7 else "cpu"; assert DEV == "cpu", "QA-V 규약(CPU float32 · batch 1) 밖"; BATCH = 1; torch.set_num_threads(8)
sys.path.insert(0, PKG); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from turnjudge.vap_adapter import VAP, SR, FR, W as WIN, HOP  # noqa: E402
FIXED = os.environ.get("ON_FIXED_SLOT") == "1"  # 고정 slot 대조 · 기본 꺼짐
from state import Commit, Observed, frames_from_runs, frames_from_segments  # noqa: E402
os.makedirs(OUTD, exist_ok=True); PAD = 0.05
vap = VAP(f"{W}/VoiceActivityProjection", f"{W}/v71/best.pt", DEV)
DSR = {json.loads(l)["piece"]: json.loads(l) for l in open(DS, encoding="utf-8")}
WAVR = os.environ.get("ON_WAV", f"{W}/train71517/wav")
FD = json.load(open(os.environ.get("ON_FDIAR", f"{W}/h2/diar_holdout2.json")))["full"] if COND == "S1" else None
pieces = json.load(open(LIST, encoding="utf-8")); t0 = time.time(); n = 0; log = {"조건": COND, "조각": 0, "slot 미형성": 0}
for pc in sorted(pieces):
    out = f"{OUTD}/{pc}.npz"
    if os.path.exists(out): continue
    r = DSR[pc]; cm = Commit(r["chunk_end"], r["chunk_frames"])
    act = frames_from_runs(r["act"], cm.n) if COND == "S2" else frames_from_segments(FD.get(pc, []), r["D"])
    ob = Observed(act, cm, fixed=FIXED)
    x, sr = sf.read(f"{WAVR}/{pc}.wav", dtype="float32"); x = x[:, 0] if x.ndim > 1 else x; nn = len(x); dur = nn / SR
    nf = int(dur * FR) + 1; pn = {o: np.full(nf, np.nan, np.float32) for o in (0, 1)}
    if len(ob.slots) == 2:
        mk = {c: np.zeros(nn, bool) for c in ob.slots}
        for c in ob.slots:
            sg = ob.segments(c) if COND == "S2" else [(float(a), float(b)) for a, b, s in FD.get(pc, []) if int(s) == c]
            for a, b in sg: mk[c][max(0, int((a - PAD) * SR)):min(nn, int((b + PAD) * SR))] = True
        s0, s1 = ob.slots
        chans = {0: np.stack([np.where(mk[s0], x, 0), np.where(mk[s1], x, 0)]).astype(np.float32), 1: np.stack([np.where(mk[s1], x, 0), np.where(mk[s0], x, 0)]).astype(np.float32)}
        L = int(WIN * SR); starts = [0.0] + list(np.arange(HOP, max(HOP, dur - HOP) + 1e-6, HOP))
        for o in (0, 1):
            xb = []
            for st in starts:
                a = int(st * SR); seg = chans[o][:, a:a + L]
                if seg.shape[1] < L: seg = np.pad(seg, ((0, 0), (0, L - seg.shape[1])))
                xb.append(seg)
            for j in range(0, len(xb), BATCH):
                outp = vap.pnow(np.stack(xb[j:j + BATCH]))
                for rr, st in enumerate(starts[j:j + BATCH]):
                    f0 = int(st * FR); keep0 = 0 if st == 0.0 else int(HOP * FR)
                    for k in range(keep0, outp.shape[1]):
                        if f0 + k < nf: pn[o][f0 + k] = outp[rr, k]
    else:
        log["slot 미형성"] += 1
    np.savez_compressed(out, p0=pn[0], p1=pn[1], slots=np.array(ob.slots, int), ready_t=np.array([ob.ready_t]))
    n += 1
    if n % 100 == 0: print(n, "/", len(pieces), f"{time.time() - t0:.0f}s", flush=True)
log["조각"] = n; log["기기"] = DEV; log["batch"] = BATCH; log["스레드"] = torch.get_num_threads(); log["torch"] = torch.__version__; log["script sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest(); log["초"] = round(time.time() - t0, 1)
json.dump(log, open(f"{OUTD}/_log_{os.path.splitext(os.path.basename(LIST))[0]}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)  # 분할 실행 시 분할마다 따로; print("VAPONLINEDONE", json.dumps(log, ensure_ascii=False), flush=True)
