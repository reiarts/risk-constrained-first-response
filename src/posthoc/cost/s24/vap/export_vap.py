"""VAP(v71/best.pt) → ONNX 원판 · ONNX 8비트(동적) 내보내기와 정확성 검사(개발 전용 장치 이식 탐색).

- 입력: (1, 2, 320000) float32 = 20초 창 · 16kHz · 두 채널(말하던 사람 · 상대). 출력: p_now[:, :, 1](상대 차례 확률 · 프레임별).
- 원판 PyTorch(turnjudge.vap_adapter.VAP 와 같은 생성 · probs) ↔ ONNX(onnxruntime CPU) 출력 차를 잰다.
- 8비트: onnxruntime.quantization.quantize_dynamic(MatMul · Gemm · QInt8 가중치). 서버 fbgemm 8비트 판(torch quantize_dynamic)과 **다른 새 산출물**이다.
- 검사 입력: 개발 71517 val2 wav 중 이름 순 첫 두 파일의 첫 20초를 두 채널로 둔 창 2개((A,B) · (B,A)).
  화자 분리 마스크는 쓰지 않는다(수치 등가 검사용 · 연구 스트림 재현이 아님).
사용: python3 export_vap.py <vap_root> <ckpt> <pkg> <wav_dir> <out_dir>
"""
import glob, json, os, sys, time, hashlib
import numpy as np, soundfile as sf, torch

VR, CK, PKG, WD, O = sys.argv[1:6]
sys.path.insert(0, PKG)
from turnjudge.vap_adapter import VAP, SR, W
torch.set_num_threads(4)
L = int(W * SR)
v = VAP(VR, CK); m = v.model


class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.probs(x)["p_now"][:, :, 1]


wm = Wrap(m).eval()
fs = sorted(glob.glob(os.path.join(WD, "*.wav")))[:2]
xs = []
for f in fs:
    a, sr = sf.read(f, dtype="float32"); assert sr == SR
    a = a if a.ndim == 1 else a.mean(1); a = a[:L]; xs.append(np.pad(a, (0, L - len(a))))
X = [np.stack([xs[0], xs[1]])[None].astype(np.float32), np.stack([xs[1], xs[0]])[None].astype(np.float32)]
with torch.no_grad():
    ref = [wm(torch.from_numpy(x)).numpy() for x in X]

p32, p8 = os.path.join(O, "vap_fp32.onnx"), os.path.join(O, "vap_q8.onnx")
t0 = time.time()
torch.onnx.export(wm, torch.from_numpy(X[0]), p32, input_names=["x"], output_names=["p1"], opset_version=17, do_constant_folding=True)
res = {"wav": [os.path.basename(f) for f in fs], "export 초": time.time() - t0, "torch": torch.__version__}
import onnx, onnxruntime as ort
onnx.checker.check_model(onnx.load(p32))
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(p32, p8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
res["ort"] = ort.__version__


def sess(p):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1
    return ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])


for name, p in (("fp32", p32), ("q8", p8)):
    s = sess(p); out = [s.run(None, {"x": x})[0] for x in X]
    d = [float(np.max(np.abs(o - r))) for o, r in zip(out, ref)]
    r4 = [float(np.mean(np.round(o, 4) == np.round(r, 4))) for o, r in zip(out, ref)]
    for _ in range(3): s.run(None, {"x": X[0]})
    lat = []
    for i in range(20):
        t = time.perf_counter(); s.run(None, {"x": X[i % 2]}); lat.append(time.perf_counter() - t)
    res[name] = {"bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
                 "출력 모양": list(out[0].shape), "원판 대비 최대 차": d, "4자리 반올림 일치율": r4,
                 "서버 ORT 4스레드 창 1개 초(중앙)": float(np.median(lat))}
    np.save(os.path.join(O, f"ref_out_{name}.npy"), np.stack(out))
np.save(os.path.join(O, "ref_in.npy"), np.concatenate(X)); np.save(os.path.join(O, "ref_out_torch.npy"), np.concatenate(ref))
json.dump(res, open(os.path.join(O, "export_vap.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("VAPEXPORT", json.dumps(res, ensure_ascii=False))
