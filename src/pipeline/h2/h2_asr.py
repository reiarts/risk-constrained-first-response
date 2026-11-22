"""h2_asr — 화자 분리 구간으로 마스킹한 채널별 음성을 스트리밍 ASR(Nemotron RNNT)로 인식한다. wav 루트와 모델 revision(snapshot)을 인자로 받는다.
  인식 루프 · lookahead 6 · greedy · chunk/reset · 도착 시각 규칙 · 원정밀도. revision 은 config 에 기록한다.
  ⚠ 처리 시간 p(와 그로부터의 done)는 기기 · 동시 부하에 따라 달라진다. 동일성 확인은 tokens(누적 프레임 · id)와 chunks 의 e · n 으로 하고 p · done 은 분포만 비교한다.
사용(GPU): python3 h2_asr.py <분리 json> <스트림 jsonl> <출력 채널 jsonl> <wav 루트> <revision> [조각 수 상한]
"""
import collections
import hashlib
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import transformers
from transformers import AutoModelForRNNT, AutoProcessor

DI, ST, CH, WAV, REV = sys.argv[1:6]
LIMIT = int(sys.argv[6]) if len(sys.argv) > 6 else None
SR, PAD = 16000, 0.05
dev_ = "cuda"
mid = "nvidia/nemotron-3.5-asr-streaming-0.6b"
proc = AutoProcessor.from_pretrained(mid, revision=REV)
m = AutoModelForRNNT.from_pretrained(mid, revision=REV).eval().to(dev_)
proc.set_num_lookahead_tokens(6)
LANG = "ko-KR"
hop, nfft = proc.feature_extractor.hop_length, proc.feature_extractor.n_fft
BLANK = m.config.blank_token_id
MAXS = m.max_symbols_per_step
tok = proc.tokenizer
json.dump({"model": mid, "revision": REV, "transformers": transformers.__version__, "torch": torch.__version__, "lookahead": 6, "lang": LANG, "wav_root": WAV,
           "gpu": torch.cuda.get_device_name(0), "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}, open(CH + ".config.json", "w"), indent=1)


def slices(audio):
    yield True, audio[: proc.num_samples_first_audio_chunk], proc.num_samples_first_audio_chunk
    mf = proc.num_mel_frames_first_audio_chunk
    s = mf * hop - nfft // 2
    while (e := s + proc.num_samples_per_audio_chunk) < audio.shape[0]:
        yield False, audio[s:e], e
        mf += proc.num_mel_frames_per_audio_chunk
        s = mf * hop - nfft // 2


@torch.no_grad()
def step(state, feats, pid):
    enc = m.get_audio_features(input_features=feats.to(dev_), prompt_ids=pid, past_key_values=state["pkv"], padding_cache=state["pc"],
                               use_cache=True, num_lookahead_tokens=6)
    state["pkv"], state["pc"] = enc.past_key_values, enc.padding_cache
    E = enc.pooler_output[0]
    out = []
    for t in range(E.shape[0]):
        for _ in range(MAXS):
            if state["dec"] is None:
                emb = m.decoder.embedding(torch.tensor([[state["last"]]], device=dev_))
                hc = None if state["h"] is None else (state["h"], state["c"])
                o, (h, c) = m.decoder.lstm(emb, hc)
                state["dec"], state["h"], state["c"] = m.decoder.decoder_projector(o)[0, 0], h, c
            lo = m.joint(state["dec"], E[t]).float()
            k = int(lo.argmax())
            if k == BLANK:
                break
            out.append((t, k, float(torch.softmax(lo, -1)[k]))); state["last"] = k; state["dec"] = None
    return out, int(E.shape[0])


def run_channel(chan):
    state = {"pkv": None, "pc": None, "h": None, "c": None, "dec": None, "last": BLANK}
    pid = None; done_prev = 0.0; cum = 0; CK, TK = [], []
    for k, (first, aud, end) in enumerate(slices(chan)):
        torch.cuda.synchronize(); st = time.perf_counter()
        inp = proc(aud, sampling_rate=SR, is_streaming=True, is_first_audio_chunk=first, language=LANG, return_tensors="pt")
        feats = inp.input_features[:, : proc.num_mel_frames_first_audio_chunk, :] if first else inp.input_features
        if pid is None:
            pid = inp["prompt_ids"].to(dev_) if "prompt_ids" in inp else None
        toks, n = step(state, feats, pid)
        torch.cuda.synchronize(); p = time.perf_counter() - st
        e = end / SR; done = max(e, done_prev) + p; done_prev = done
        CK.append([e, p, done, n])
        for j, kk, pr in toks:
            TK.append([cum + j, k, j, kk, tok.convert_ids_to_tokens([kk])[0], pr])
        cum += n
    return CK, TK


D = json.load(open(DI))["full"]
targets = []
for l in open(ST, encoding="utf-8"):
    s = json.loads(l)
    if "rows" in s:
        targets.append((s["piece"], s["split"], s["spk"]))
have = set()
if os.path.exists(CH):
    have = {(r["piece"], r["spk"]) for r in map(json.loads, open(CH, encoding="utf-8"))}
fc = open(CH, "a", encoding="utf-8")
run_channel(np.zeros(SR * 3, np.float32))  # 예열
t0, npc, audio_s, peak = time.time(), 0, 0.0, 0
for piece, split, spk in sorted(targets):
    if LIMIT is not None and npc >= LIMIT:
        break
    if all((piece, sp) in have for sp in spk):
        continue
    x, _ = sf.read(f"{WAV}/{piece}.wav", dtype="float32")
    x = x[:, 0] if x.ndim > 1 else x
    nn = len(x)
    mk = {sp: np.zeros(nn, bool) for sp in spk}
    for a, b, sp in D[piece]:
        sp = int(sp)
        if sp in mk:
            mk[sp][max(0, int((float(a) - PAD) * SR)):min(nn, int((float(b) + PAD) * SR))] = True
    lines = []
    for sp in spk:
        CK, TK = run_channel(np.where(mk[sp], x, 0).astype(np.float32)); audio_s += nn / SR
        lines.append({"piece": piece, "split": split, "spk": sp, "dur": nn / SR, "chunks": CK, "tokens": TK})
    for r in lines:
        fc.write(json.dumps(r, ensure_ascii=False) + "\n")
    fc.flush(); npc += 1; peak = max(peak, torch.cuda.max_memory_allocated())
    if npc % 20 == 0 or LIMIT:
        print(npc, "/", len(targets), "조각", f"음성 {audio_s:.0f}s", f"벽시계 {time.time() - t0:.0f}s", f"peak {peak / 2**30:.2f}GiB", flush=True)
fc.close()
print("H2ASRDONE", npc, "조각", f"음성 {audio_s:.0f}s", f"벽시계 {time.time() - t0:.0f}s", f"peak {peak / 2**30:.2f}GiB", flush=True)
