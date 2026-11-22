"""기존 1 기준선 — 71517 2인발화로 적응한 **비조건** VAP(공개 체크포인트에서 시작).

자료: split_71517.json 의 train(학습) · dev(시점 선택). test 는 쓰지 않는다.
입력(평가와 같은 전처리): 사람 전사 어절 구간(transcription.segments ⊂ 문장 화자)으로
  혼합 모노를 가린 유사 2채널(±0.05초) · 음성 활동 정답(50Hz) = 화자별 어절 구간(여유 없음)
  · 두 화자 순서를 모두 넣는다(평가에서 사건 화자를 ch0 에 두므로 채널 대칭 학습)
조각: 20초 입력 + 2초 지평 · train 10초 보폭 · dev 20초 보폭 · 조각(파일) 끝을 넘지 않음
학습: 원 저장소 objective(loss_vap + loss_vad) · CPC 인코더 고정 · AdamW lr 1e-5 · 배치 8 · 최대 8에폭 ·
      dev loss_vap 가 2에폭 연속 나아지지 않으면 멈춤 · 최저 dev 에폭 → best.pt
캐시: 조각별 npz(숫자 배열만 · 메타는 JSON 문자열) · 키 = 파일명 + 전처리 버전(PREP)
사용: python train_vap_71517.py --root <vap1 폴더> --out <폴더> [--smoke]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--patience", type=int, default=2)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--seed", type=int, default=20261028)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
R = a.root
sys.path.insert(0, f"{R}/VoiceActivityProjection")
cwd = os.getcwd(); os.chdir(f"{R}/VoiceActivityProjection")
from vap.model import VapConfig, VapGPT  # noqa: E402

SR, FHZ, PAD, WIN, HOR = 16000, 50, 0.05, 20.0, 2.0
PREP = "71517-seg-pad0.05-v1"
random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed)
os.makedirs(a.out, exist_ok=True)
CACHE = f"{R}/cache71517"; os.makedirs(CACHE, exist_ok=True)


def sec(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def build(base):
    cp = f"{CACHE}/{hashlib.md5((base + PREP).encode()).hexdigest()[:16]}.npz"
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=False)
        return z["x"], z["v"], json.loads(str(z["meta"]))
    d = json.load(open(f"{R}/val2/json/{base}.json", encoding="utf-8-sig"))
    sents = d["transcription"]["sentences"]
    segs = d["transcription"]["segments"]
    words = []
    for s in sents:
        a0, b0 = sec(s["startTime"]), sec(s["endTime"])
        ws = [(sec(x["startTime"]), sec(x["endTime"])) for x in segs
              if a0 - 0.01 <= sec(x["startTime"]) and sec(x["endTime"]) <= b0 + 0.01]
        words += [(w0, w1, s["speakerId"]) for w0, w1 in (ws or [(a0, b0)])]
    spks = sorted({w[2] for w in words})
    pcm, sr = sf.read(f"{R}/val2/wav/{base}.wav", dtype="int16")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    assert sr == SR
    n = len(pcm); m = int(n / SR * FHZ) + 1
    if len(spks) != 2:
        meta = {"skip": "화자 수 %d" % len(spks)}
        np.savez(cp, x=np.zeros((0, 2), np.int16), v=np.zeros((0, 2), np.uint8), meta=json.dumps(meta))
        return np.zeros((0, 2), np.int16), np.zeros((0, 2), np.uint8), meta
    mask = {s: np.zeros(n, bool) for s in spks}
    vad = np.zeros((m, 2), np.uint8)
    for w0, w1, s in words:
        mask[s][max(0, int((w0 - PAD) * SR)):min(n, int((w1 + PAD) * SR))] = True
        vad[int(w0 * FHZ):int(w1 * FHZ) + 1, spks.index(s)] = 1
    x = np.stack([np.where(mask[spks[0]], pcm, 0), np.where(mask[spks[1]], pcm, 0)], 1).astype(np.int16)
    meta = {"sec": round(n / SR, 1), "spks": spks, "act": [round(float(vad[:, 0].mean()), 3), round(float(vad[:, 1].mean()), 3)]}
    np.savez(cp, x=x, v=vad, meta=json.dumps(meta, ensure_ascii=False))
    return x, vad, meta


split = json.load(open(f"{R}/split_71517.json", encoding="utf-8"))
use = {s: sorted(k for k, v in split.items() if v["split"] == s) for s in ("train", "dev")}
if a.smoke:
    use = {"train": use["train"][:6], "dev": use["dev"][:2]}
wins = {"train": [], "dev": []}
skipped, t0 = 0, time.time()
for sp, names in use.items():
    for b in names:
        x, v, meta = build(b)
        if meta.get("skip") or len(v) == 0:
            skipped += 1; continue
        step = 10.0 if sp == "train" else WIN
        t = 0.0
        while (t + WIN + HOR) * FHZ <= len(v) and (t + WIN) * SR <= len(x):
            for flip in (False, True):  # 두 화자 순서
                wins[sp].append((x, v, t, flip))
            t += step
print("조각 train", len(use["train"]), "dev", len(use["dev"]), "건너뜀", skipped,
      "창 train", len(wins["train"]), "dev", len(wins["dev"]), f"{time.time() - t0:.0f}s", flush=True)


def batch(items):
    xs, vs = [], []
    for x, v, t, flip in items:
        s = int(t * SR); f = int(t * FHZ)
        xx = x[s:s + int(WIN * SR)].T.astype(np.float32) / 32768.0
        vv = v[f:f + int((WIN + HOR) * FHZ)].astype(np.float32)
        if flip:
            xx, vv = xx[::-1].copy(), vv[:, ::-1].copy()
        xs.append(torch.from_numpy(xx)); vs.append(torch.from_numpy(vv))
    return torch.stack(xs).cuda(), torch.stack(vs).cuda()


conf = VapConfig(); conf.load_pretrained = 0
model = VapGPT(conf)
print("load", model.load_state_dict(torch.load("example/VAP_3mmz3t0u_50Hz_ad20s_134-epoch9-val_2.56.pt", map_location="cpu")))
os.chdir(cwd)
model.cuda()
for nme, p in model.named_parameters():
    if nme.startswith("encoder."):
        p.requires_grad_(False)
train_p = [p for p in model.parameters() if p.requires_grad]
print("고정", sum(p.numel() for p in model.parameters() if not p.requires_grad), "학습", sum(p.numel() for p in train_p), flush=True)
opt = torch.optim.AdamW(train_p, lr=a.lr)


def losses(xb, vb):
    out = model(xb)
    return model.objective.loss_vap(out["logits"], model.objective.get_labels(vb)), model.objective.loss_vad(out["vad"], vb)


@torch.no_grad()
def evaluate():
    model.eval(); lv = ld = n = 0.0
    for i in range(0, len(wins["dev"]), a.bs):
        xb, vb = batch(wins["dev"][i:i + a.bs]); l1, l2 = losses(xb, vb)
        lv += l1.item() * len(xb); ld += l2.item() * len(xb); n += len(xb)
    model.train()
    return lv / max(1, n), ld / max(1, n)


hist = []
v0 = evaluate(); hist.append({"epoch": 0, "dev_vap": v0[0], "dev_vad": v0[1]})
print("시작 dev vap/vad", [round(z, 4) for z in v0], flush=True)
best, bad = (0, v0[0]), 0
torch.save(model.state_dict(), f"{a.out}/ep0.pt")
model.train()
for ep in range(1, (1 if a.smoke else a.epochs) + 1):
    order = list(range(len(wins["train"]))); random.shuffle(order)
    if a.smoke:
        order = order[:5 * a.bs]
    for k in range(0, len(order), a.bs):
        xb, vb = batch([wins["train"][j] for j in order[k:k + a.bs]])
        l1, l2 = losses(xb, vb)
        opt.zero_grad(); (l1 + l2).backward()
        torch.nn.utils.clip_grad_norm_(train_p, 5.0); opt.step()
        if (k // a.bs) % 200 == 0 or a.smoke:
            print(f"에폭 {ep} {k // a.bs}/{len(order) // a.bs} vap {l1.item():.3f} vad {l2.item():.3f} "
                  f"{time.time() - t0:.0f}s 메모리 {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    v = evaluate(); hist.append({"epoch": ep, "dev_vap": v[0], "dev_vad": v[1], "sec": round(time.time() - t0)})
    print("에폭", ep, "dev vap/vad", [round(z, 4) for z in v], flush=True)
    torch.save(model.state_dict(), f"{a.out}/ep{ep}.pt")
    if v[0] < best[1]:
        best, bad = (ep, v[0]), 0
    else:
        bad += 1
        if bad >= a.patience:
            print("조기 멈춤", flush=True); break
import shutil  # noqa: E402

shutil.copy(f"{a.out}/ep{best[0]}.pt", f"{a.out}/best.pt")
json.dump({"args": vars(a), "prep": PREP, "hist": hist, "best": best, "n_windows": {k: len(w) for k, w in wins.items()},
           "pieces": {k: len(v) for k, v in use.items()}, "skipped": skipped},
          open(f"{a.out}/train_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# 캐시 재사용 점검: 첫 조각을 다시 읽어 같은 배열이 나오는지
b0 = use["train"][0]; x1, v1, m1 = build(b0); x2, v2, m2 = build(b0)
print("캐시 재사용", bool((x1 == x2).all() and (v1 == v2).all()), "· 끝 최저 에폭", best, flush=True)
