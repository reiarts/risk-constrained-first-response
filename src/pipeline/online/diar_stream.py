# -*- coding: utf-8 -*-
"""diar_stream — 온라인 화자 분리: Nemotron-3-Diarization(rev f667ed73) 공식 streaming(ultra_low_latency · 버퍼 320ms)로 조각을 청크 단위 처리.
  청크 k 의 음성 끝 E_k 에서 그 청크가 점수를 매긴 출력 프레임(10ms · lookahead 제외)이 commit 된다(first-decision · 계산 시간 0 시뮬레이션).
  마지막 청크(is_last_audio_chunk)는 녹음 끝 D 에서 commit. 활동 = 프레임별 sigmoid(logit) > 0.5(extract_speaker_dict 와 같은 문턱).
  출력(조각마다 jsonl 한 줄): piece · D · chunk_end(초) · chunk_frames(그 청크가 낸 프레임 수) · n_frames · act{채널: [[시작 프레임, 끝 프레임), ...]}(활동이 있는 채널만) · gpu_ms(청크별 · 실측 민감도용)
사용(vllm 이미지 + transformers 5.22.0 · GPU): python3 diar_stream.py <wav 루트> <조각 목록 json> <출력 jsonl> [--mode ultra_low_latency]
"""
import json, sys, time, hashlib
import numpy as np, soundfile as sf, torch, transformers
from transformers import AutoProcessor, AutoModelForAudioFrameClassification
WAV, LIST, OUT = sys.argv[1:4]; MODE = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "ultra_low_latency"
REV = "f667ed73aee57d40cc39428eb768b4fd87a0a29e"; MID = "nvidia/Nemotron-3-Diarization"
proc = AutoProcessor.from_pretrained(MID, revision=REV); m = AutoModelForAudioFrameClassification.from_pretrained(MID, revision=REV).to("cuda").eval()
proc.set_streaming_mode(MODE); SR = proc.feature_extractor.sampling_rate
pieces = json.load(open(LIST, encoding="utf-8"))
done = set()
try:
    done = {json.loads(l)["piece"] for l in open(OUT, encoding="utf-8")}
except FileNotFoundError:
    pass
def runs(a):
    out = []; on = None
    for i, v in enumerate(a):
        if v and on is None: on = i
        if not v and on is not None: out.append([on, i]); on = None
    if on is not None: out.append([on, len(a)])
    return out
fo = open(OUT, "a", encoding="utf-8"); t0 = time.time(); n = 0
for pc in sorted(pieces):
    if pc in done: continue
    x, sr = sf.read(f"{WAV}/{pc}.wav", dtype="float32"); x = x[:, 0] if x.ndim > 1 else x; assert sr == SR
    D = len(x) / SR; spk = None; logits = []; ce = []; cf = []; gms = []
    def gen():
        yield proc(x[: proc.num_samples_first_audio_chunk], sampling_rate=SR, is_streaming=True, is_first_audio_chunk=True), proc.num_samples_first_audio_chunk, False
        mf = proc.num_mel_frames_per_step; st = proc.audio_chunk_start(mf)
        while (en := st + proc.num_samples_per_audio_chunk) <= x.shape[0]:
            yield proc(x[st:en], sampling_rate=SR, is_streaming=True, is_first_audio_chunk=False), en, False
            mf += proc.num_mel_frames_per_step; st = proc.audio_chunk_start(mf)
        yield proc(x[st:], sampling_rate=SR, is_streaming=True, is_first_audio_chunk=False, is_last_audio_chunk=True), x.shape[0], True
    with torch.inference_mode():
        for inp, en, last in gen():
            inp = inp.to("cuda", dtype=m.dtype); torch.cuda.synchronize(); t = time.perf_counter()
            o = m(**inp, speaker_cache=spk); torch.cuda.synchronize(); gms.append(round((time.perf_counter() - t) * 1000, 2))
            spk = o.speaker_cache; lg = o.logits[0].float().cpu().numpy(); logits.append(lg); cf.append(int(lg.shape[0])); ce.append(round(D if last else en / SR, 5))
    act = np.concatenate(logits, 0) > 0.0   # sigmoid(logit) > 0.5 ⇔ logit > 0
    rec = {"piece": pc, "D": round(D, 5), "mode": MODE, "chunk_end": ce, "chunk_frames": cf, "n_frames": int(act.shape[0]),
           "act": {str(c): runs(act[:, c]) for c in range(act.shape[1]) if act[:, c].any()}, "gpu_ms": gms}
    fo.write(json.dumps(rec) + "\n"); fo.flush(); n += 1
    if n % 50 == 0: print(n, "/", len(pieces), f"{time.time() - t0:.0f}s", flush=True)
fo.close()
json.dump({"rev": REV, "mode": MODE, "latency_ms": proc.streaming_latency_ms, "transformers": transformers.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "script sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}, open(OUT + ".config.json", "w"), indent=1)
print("DIARSTREAMDONE", n, f"{time.time() - t0:.0f}s", flush=True)
