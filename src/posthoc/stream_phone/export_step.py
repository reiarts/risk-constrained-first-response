# -*- coding: utf-8 -*-
"""export_step — S2s 증분 VAP(vap_stream.VapWindow)를 폰용 '한 단계(0.1초)' ONNX 그래프로 옮기는 포팅 점검(개발 전용 · 새 학습 없음).

설계
- 한 단계 = 두 채널 각 1,600표본(0.1초) → 50Hz 확정 프레임 5개(두 순서 p0 · p1).
- 합성곱 6층(CPC 5 + 인과 다운샘플)의 상태 = 각 층 입력의 남은 꼬리(창 시작의 왼쪽 0 패딩을 상태 초기값으로 표현).
  첫 단계(first)와 이후 단계(steady)는 상태 길이가 달라 그래프를 둘로 내보낸다. 창 끝 finish 는 50Hz 출력이 0개라 필요 없다(점검으로 확인).
- LSTM (h, c) 이어 감. attention K/V 캐시 14쌍(채널 탑 a · b + 스테레오 3층 × [self a · cross a · self b · cross b])은 과거 길이 P 가 가변인 입력, P+5 길이로 출력.
- ALiBi 마스크는 원 get_alibi_mask 와 같은 식(값 = j·m_h + 1 · j > i 는 −inf)을 그 자리에서 계산한다(1000×1000 상수를 넣지 않음).
검사(서버 CPU)
 A. 이 모듈(PyTorch) ↔ VapWindow(100ms 덩어리): 창 2개 × 1,000프레임 최대 차.
 B. ONNX(ORT CPU) ↔ 이 모듈(PyTorch): 같은 창의 최대 차.
 C. 참고: 원 전체 순전파 p_now ↔ VapWindow.
 D. 서버 ORT 단계 시간(1 · 4스레드 · 창 두 개 동시 = 실제 일정).
사용: python3 export_step.py <vap_root> <ckpt> <pkg> <vap_stream.py 폴더> <wav_dir> <out_dir>
"""
import glob, json, os, sys, time, hashlib
import numpy as np, soundfile as sf, torch
import torch.nn.functional as F

VR, CK, PKG, VSD, WD, O = sys.argv[1:7]
sys.path.insert(0, PKG); sys.path.insert(0, VSD)
from turnjudge.vap_adapter import VAP, SR, W
from vap_stream import VapWindow
torch.set_num_threads(4)
L = int(W * SR); STEP = 1600; NF = 5
v = VAP(VR, CK); m = v.model.eval()


def conv_specs(enc):
    ge = enc.encoder.gEncoder; ds = enc.downsample; cc = ds[1]
    out = []
    for i in range(5):
        c = getattr(ge, f"conv{i}"); out.append((c, getattr(ge, f"batchNorm{i}"), c.kernel_size[0], c.stride[0], c.padding[0]))
    out.append((cc, None, cc.kernel_size[0], cc.stride[0], cc.kernel_size[0] - 1))
    return out, ds[2], ds[3], enc.encoder.gAR.baseNet


SPECS, DLN, DACT, LSTM = conv_specs(m.encoder)
MODS = [("ch", m.ar_channel.layers[0].mha)]
for i, l in enumerate(m.ar.layers): MODS += [(f"st{i}s", l.mha), (f"st{i}c", l.mha_cross)]
CACHE_NAMES = ["cha", "chb"] + [f"st{i}{t}" for i in range(len(m.ar.layers)) for t in ("sa", "ca", "sb", "cb")]


def _attn(mha, q_in, kv_new, pk, pv):
    k = mha.unstack_heads(mha.key(kv_new)); vv = mha.unstack_heads(mha.value(kv_new))
    K = torch.cat([pk, k], 2); V = torch.cat([pv, vv], 2)
    q = mha.unstack_heads(mha.query(q_in))
    P = pk.shape[2]; Tk = K.shape[2]
    att = mha.get_scores(q, K) * mha.scale
    j = torch.arange(Tk, dtype=att.dtype).view(1, 1, 1, -1)
    i = (torch.arange(NF, dtype=att.dtype) + P).view(1, 1, -1, 1)
    bias = j * mha.m.view(1, -1, 1, 1).to(att.dtype) + 1.0
    bias = torch.where(j <= i, bias, torch.full_like(bias, float("-inf")))
    att = F.softmax(att + bias, dim=-1)
    return mha.proj(mha.stack_heads(att @ V)), K, V


def _tower(layer, x, src, cs, cc):
    z = layer.ln_self_attn(x); y, K1, V1 = _attn(layer.mha, z, z, *cs); x = x + y
    K2 = V2 = None
    if src is not None:
        z = layer.ln_src_attn(x); y, K2, V2 = _attn(layer.mha_cross, z, src, *cc); x = x + y
    return x + layer.ffnetwork(layer.ln_ffnetwork(x)), (K1, V1), (K2, V2)


class Step(torch.nn.Module):
    """forward(a, b, *conv_a[6], *conv_b[6], ha, ca, hb, cb, *caches[28]) → p0, p1, 새 상태 같은 순서."""

    def __init__(self, m): super().__init__(); self.m = m

    def enc(self, x, st, h, c):
        new = []
        y = x
        for (conv, bn, k, s, pl), sl in zip(SPECS[:5], st[:5]):
            z = torch.cat([sl, y], -1); n = (z.shape[-1] - k) // s + 1
            y = F.relu(bn(F.conv1d(z, conv.weight, conv.bias, stride=s))); new.append(z[..., n * s:])
        o, (h2, c2) = LSTM(y.transpose(1, 2), (h, c))
        conv, _, k, s, pl = SPECS[5]; z = torch.cat([st[5], o.transpose(1, 2)], -1); n = (z.shape[-1] - k) // s + 1
        y = DACT(DLN(F.conv1d(z, conv.weight, conv.bias, stride=s))); new.append(z[..., n * s:])
        return y.transpose(1, 2), new, h2, c2

    def forward(self, a, b, *s):
        sa, sb = list(s[0:6]), list(s[6:12]); ha, ca, hb, cb = s[12:16]; C = s[16:]
        cache = {n: (C[2 * i], C[2 * i + 1]) for i, n in enumerate(CACHE_NAMES)}
        za, nsa, ha2, ca2 = self.enc(a, sa, ha, ca); zb, nsb, hb2, cb2 = self.enc(b, sb, hb, cb)
        L0 = self.m.ar_channel.layers[0]; outc = {}
        xa, outc["cha"], _ = _tower(L0, za, None, cache["cha"], None)
        xb, outc["chb"], _ = _tower(L0, zb, None, cache["chb"], None)
        for i, l in enumerate(self.m.ar.layers):
            ya, outc[f"st{i}sa"], outc[f"st{i}ca"] = _tower(l, xa, xb, cache[f"st{i}sa"], cache[f"st{i}ca"])
            yb, outc[f"st{i}sb"], outc[f"st{i}cb"] = _tower(l, xb, xa, cache[f"st{i}sb"], cache[f"st{i}cb"])
            xa, xb = ya, yb
        ps = []
        for X1, X2 in ((xa, xb), (xb, xa)):
            probs = self.m.vap_head(self.m.ar.combinator(X1, X2)).softmax(dim=-1)
            ps.append(self.m.objective.probs_next_speaker_aggregate(probs, from_bin=0, to_bin=1)[0, :, 1])
        flat = []
        for n in CACHE_NAMES: flat += list(outc[n])
        return (ps[0], ps[1], *nsa, *nsb, ha2, ca2, hb2, cb2, *flat)


def init_state(first_like=None):
    """첫 단계 상태: 합성곱 꼬리 = 왼쪽 패딩 0 · LSTM 0 · 캐시 길이 0."""
    st = []
    for _ in range(2):
        for conv, _, k, s, pl in SPECS: st.append(torch.zeros(1, conv.in_channels, pl))
    nl, hd = LSTM.num_layers, LSTM.hidden_size
    st += [torch.zeros(nl, 1, hd) for _ in range(4)]
    for n, mod in [("cha", MODS[0][1]), ("chb", MODS[0][1])] + [(f"st{i}{t}", (l.mha if t[0] == "s" else l.mha_cross)) for i, l in enumerate(m.ar.layers) for t in ("sa", "ca", "sb", "cb")]:
        H = mod.num_heads; dh = mod.key.out_features // H
        st += [torch.zeros(1, H, 0, dh), torch.zeros(1, H, 0, dh)]
    return st


step = Step(m).eval()


@torch.no_grad()
def run_py(a, b):
    """한 창(20초)을 이 모듈로 200단계 → (p0, p1) 1000 · 단계별 상태 길이 기록."""
    st = init_state(); p0, p1 = [], []; lens = []
    for t in range(L // STEP):
        out = step(torch.from_numpy(a[None, None, t * STEP:(t + 1) * STEP]), torch.from_numpy(b[None, None, t * STEP:(t + 1) * STEP]), *st)
        p0.append(out[0].numpy()); p1.append(out[1].numpy()); st = list(out[2:])
        lens.append(tuple(int(x.shape[-1]) for x in st[:6]))
    return np.concatenate(p0), np.concatenate(p1), lens


@torch.no_grad()
def run_vw(a, b):
    w = VapWindow(m); p0 = np.full(1000, np.nan, np.float32); p1 = p0.copy(); outs = []
    for t in range(L // STEP):
        r = w.feed(a[t * STEP:(t + 1) * STEP], b[t * STEP:(t + 1) * STEP])
        if r is not None: outs.append(r)
    outs += w.finish()
    for j0, q0, q1 in outs: p0[j0:j0 + len(q0)] = q0; p1[j0:j0 + len(q1)] = q1
    return p0, p1, [len(q0) for _, q0, _ in outs]


fs = sorted(glob.glob(os.path.join(WD, "*.wav")))[:2]
xs = []
for f in fs:
    x, sr = sf.read(f, dtype="float32"); assert sr == SR
    x = x if x.ndim == 1 else x.mean(1); x = x[:L]; xs.append(np.pad(x, (0, L - len(x))).astype(np.float32))
WINS = [(xs[0], xs[1]), (xs[1], xs[0])]
res = {"wav": [os.path.basename(f) for f in fs], "torch": torch.__version__, "단계 표본": STEP, "단계당 프레임": NF}

# A · C
A = []
for a, b in WINS:
    q0, q1, lens = run_py(a, b); r0, r1, vwcounts = run_vw(a, b)
    with torch.no_grad(): full = m.probs(torch.from_numpy(np.stack([a, b])[None]))["p_now"][0, :, 1].numpy()
    A.append({"이 모듈 ↔ VapWindow 최대 차": float(max(np.nanmax(np.abs(q0 - r0)), np.nanmax(np.abs(q1 - r1)))),
              "VapWindow NaN": int(np.isnan(r0).sum()), "VapWindow 덩어리별 프레임 수(처음 3 · 끝 3)": vwcounts[:3] + vwcounts[-3:],
              "원 전체 순전파 ↔ VapWindow(p0) 최대 차": float(np.nanmax(np.abs(full - r0))),
              "상태 길이 첫 단계 뒤 · 이후 종류": [lens[0], sorted(set(lens[1:]))]})
res["A · C"] = A
STEADY = [int(x) for x in A[0]["상태 길이 첫 단계 뒤 · 이후 종류"][1][0]]
assert len(A[0]["상태 길이 첫 단계 뒤 · 이후 종류"][1]) == 1, "이후 상태 길이가 일정하지 않음"
res["이후 단계 합성곱 상태 길이"] = STEADY

# 내보내기
import onnx, onnxruntime as ort
names_in = ["a", "b"] + [f"sa{i}" for i in range(6)] + [f"sb{i}" for i in range(6)] + ["ha", "ca", "hb", "cb"] + [f"{n}_{kv}" for n in CACHE_NAMES for kv in ("k", "v")]
names_out = ["p0", "p1"] + [f"n_{x}" for x in names_in[2:]]
dyn = {f"{n}_{kv}": {2: "P"} for n in CACHE_NAMES for kv in ("k", "v")}
dyn.update({f"n_{n}_{kv}": {2: "P5"} for n in CACHE_NAMES for kv in ("k", "v")})
ex_a = torch.from_numpy(WINS[0][0][None, None, :STEP]); ex_b = torch.from_numpy(WINS[0][1][None, None, :STEP])
with torch.no_grad():
    st0 = init_state(); o0 = step(ex_a, ex_b, *st0); st1 = list(o0[2:])
paths = {}
for tag, st in (("first", st0), ("steady", st1)):
    p = os.path.join(O, f"vap_step_{tag}.onnx"); t0 = time.time()
    torch.onnx.export(step, (ex_a, ex_b, *st), p, input_names=names_in, output_names=names_out, dynamic_axes=dyn, opset_version=17, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(p)); paths[tag] = p
    res[f"{tag} 내보내기"] = {"초": round(time.time() - t0, 1), "bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
res["ort"] = ort.__version__


def sess(p, th):
    so = ort.SessionOptions(); so.intra_op_num_threads = th; so.inter_op_num_threads = 1
    return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])


def run_ort(S, a, b, times=None):
    st = [x.numpy() for x in init_state()]; p0, p1 = [], []
    for t in range(L // STEP):
        feed = {"a": a[None, None, t * STEP:(t + 1) * STEP], "b": b[None, None, t * STEP:(t + 1) * STEP]}
        feed.update({n: x for n, x in zip(names_in[2:], st)})
        s = S["first"] if t == 0 else S["steady"]; t1 = time.perf_counter()
        out = s.run(None, feed)
        if times is not None: times.append(time.perf_counter() - t1)
        p0.append(out[0]); p1.append(out[1]); st = out[2:]
    return np.concatenate(p0), np.concatenate(p1)


B = []
S4 = {k: sess(p, 4) for k, p in paths.items()}
for a, b in WINS:
    q0, q1, _ = run_py(a, b); o0, o1 = run_ort(S4, a, b)
    B.append({"ONNX ↔ 이 모듈 최대 차": float(max(np.abs(o0 - q0).max(), np.abs(o1 - q1).max())),
              "4자리 일치율": float(np.mean(np.round(o0, 4) == np.round(q0, 4)))})
res["B"] = B

# D. 단계 시간(창 하나를 200단계 · 창 두 개 동시 일정은 단계당 두 번 실행으로 환산해 함께 적음)
for th in (1, 4):
    S = {k: sess(p, th) for k, p in paths.items()}; run_ort(S, *WINS[0])
    tt = []; run_ort(S, *WINS[0], times=tt); run_ort(S, *WINS[1], times=tt)
    a_ = np.array(tt) * 1000
    res[f"서버 ORT {th}스레드 단계 ms"] = {"p50": float(np.median(a_)), "p95": float(np.percentile(a_, 95)), "p99": float(np.percentile(a_, 99)), "max": float(a_.max()),
                                       "앞 20단계 p50": float(np.median(a_[:20])), "뒤 20단계 p50": float(np.median(a_[180:200])),
                                       "창 두 개 동시 단계(=2회) 추정 p50": float(2 * np.median(a_))}
# 폰 검사용 입력 · 참조 출력
np.save(os.path.join(O, "step_in.npy"), np.stack([np.stack(w) for w in WINS]))
q0, q1, _ = run_py(*WINS[0]); np.save(os.path.join(O, "step_ref_w0.npy"), np.stack([q0, q1]))
json.dump(res, open(os.path.join(O, "export_step.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("STEPEXPORT", json.dumps(res, ensure_ascii=False))
