"""h2_events — 참조 사건(턴 전환 후보 시점)을 만든다. json/wav 루트 · 조각 목록 · 조각 메타를 인자로 받는다.
  정답 채널의 VAP 점수는 만들지 않는다(정책 재생에 쓰이지 않고, 정답을 특징에 섞지 않기 위함).
  사건 규칙: 사람 전사 어절 끝 t · 다음 어절(누구든)까지 gap ≥ 0.35 · Silero 가 [t+0.1, t+0.3] 의 절반 넘게 음성이면 제외 · label = 다음 어절 화자가 같으면 hold / 다르면 shift · sent_end · gap_voiced.
  화자 2명이 아닌 조각은 건너뛴다. 메타: Validation 은 split_71517 의 (pair · split · date · script · sub) · Training 은 manifest(pair = comp · split = holdout2/calibration · date/script/sub = None).
사용: python3 h2_events.py <json 루트> <wav 루트> <조각 목록 json> <메타 json> <출력 jsonl>
"""
import json
import sys
import time

import numpy as np
import soundfile as sf
import torch
from silero_vad import load_silero_vad

JS, WAV, LISTF, METAF, OUT = sys.argv[1:6]
SR, PAD = 16000, 0.05
VAD = load_silero_vad()
pieces = sorted(json.load(open(LISTF, encoding="utf-8"))); META = json.load(open(METAF, encoding="utf-8"))


def sec(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


fo = open(OUT, "w", encoding="utf-8"); t0, n_ev, n_skip = time.time(), 0, 0
for fi, base in enumerate(pieces):
    meta = META[base]
    d = json.load(open(f"{JS}/{base}.json", encoding="utf-8-sig"))
    y = int(str(d["audio"]["recordDate"])[:4])
    age = {s["speakerId"]: y - int(s["birthYear"]) for s in d["speaker"] if s.get("birthYear")}
    sents = sorted(d["transcription"]["sentences"], key=lambda s: sec(s["startTime"]))
    segs = d["transcription"]["segments"]
    words = []
    for s in sents:
        a0, b0 = sec(s["startTime"]), sec(s["endTime"])
        ws = sorted((sec(x["startTime"]), sec(x["endTime"])) for x in segs
                    if a0 - 0.01 <= sec(x["startTime"]) and sec(x["endTime"]) <= b0 + 0.01) or [(a0, b0)]
        words += [(w0, w1, s["speakerId"], i == len(ws) - 1) for i, (w0, w1) in enumerate(ws)]
    words.sort()
    spks = sorted({w[2] for w in words})
    if len(spks) != 2:
        n_skip += 1; continue
    x, sr = sf.read(f"{WAV}/{base}.wav", dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    n = len(x)
    VAD.reset_states()
    vp = np.array([VAD(torch.from_numpy(x[i:i + 512]), sr).item() for i in range(0, n - 512, 512)]) >= 0.5
    evs = []
    for k in range(len(words) - 1):
        a0, b0, s, send = words[k]
        nxt = words[k + 1]
        gap = nxt[0] - b0
        if gap < 0.35:
            continue
        w0, w1 = int((b0 + 0.1) / 0.032), int((b0 + 0.3) / 0.032)
        if w1 > w0 and vp[w0:w1].mean() > 0.5:
            continue
        g0, g1 = int(b0 / 0.032), int(nxt[0] / 0.032)
        evs.append({"piece": base, "pair": meta["pair"], "split": meta["split"], "date": meta.get("date"), "script": meta.get("script"),
                    "sub": meta.get("sub"), "spk": s, "age": age.get(s), "t": round(b0, 3), "gap": round(gap, 3),
                    "label": "hold" if nxt[2] == s else "shift", "sent_end": bool(send),
                    "gap_voiced": round(float(vp[g0:g1].mean()) if g1 > g0 else 0.0, 3)})
    for e in evs:
        fo.write(json.dumps(e, ensure_ascii=False) + "\n")
    n_ev += len(evs)
    if (fi + 1) % 100 == 0:
        fo.flush(); print(fi + 1, "/", len(pieces), "사건", n_ev, f"{time.time() - t0:.0f}s", flush=True)
fo.close()
print("H2EVDONE 조각", len(pieces), "건너뜀(화자≠2)", n_skip, "사건", n_ev, f"{time.time() - t0:.0f}s", flush=True)
