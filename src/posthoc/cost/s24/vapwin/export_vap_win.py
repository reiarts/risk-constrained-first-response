"""짧은 창 VAP(SPEC-C12 v0.3) ONNX 내보내기 — 같은 가중치(v71/best.pt) · 입력은 기존 측정기와 같은 (1, 2, 320000)(20초) 이고
모델 안에서 **마지막 Lw 표본만** 잘라 계산한다(Lw = 4초 · 8초). 출력 = 그 짧은 창의 p_now[:, :, 1] 프레임.
측정기(VapBench.kt · L=320000 고정)를 다시 빌드하지 않기 위한 방식이며, 계산량은 짧은 창 그대로다(자르기 비용만 더함).
검사: PyTorch 로 같은 마지막 Lw 표본을 직접 넣은 출력과 ONNX 출력의 최대 차.
사용: python3 export_vap_win.py <vap_root> <ckpt> <pkg> <ref_in.npy> <out_dir>
"""
import json, os, sys, time, hashlib
import numpy as np, torch
VR, CK, PKG, RI, O = sys.argv[1:6]
sys.path.insert(0, PKG)
from turnjudge.vap_adapter import VAP, SR
torch.set_num_threads(4)
m = VAP(VR, CK).model.eval()
X = np.load(RI).astype(np.float32)                      # 기존 측정 입력 2창 (2, 2, 320000)
class Wrap(torch.nn.Module):
    def __init__(self, m, lw): super().__init__(); self.m = m; self.lw = lw
    def forward(self, x): return self.m.probs(x[:, :, -self.lw:])["p_now"][:, :, 1]
import onnx, onnxruntime as ort
res = {"torch": torch.__version__, "ort": ort.__version__}
for w in (4, 8):
    lw = int(w * SR); wm = Wrap(m, lw).eval(); p = os.path.join(O, f"vap_w{w}.onnx")
    torch.onnx.export(wm, torch.from_numpy(X[:1]), p, input_names=["x"], output_names=["p1"], opset_version=17, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(p))
    with torch.no_grad(): ref = np.concatenate([m.probs(torch.from_numpy(X[i:i + 1, :, -lw:]))["p_now"][:, :, 1].numpy() for i in range(2)])
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.inter_op_num_threads = 1; s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    out = np.concatenate([s.run(None, {"x": X[i:i + 1]})[0] for i in range(2)])
    for _ in range(3): s.run(None, {"x": X[:1]})
    lat = []
    for i in range(20):
        t = time.perf_counter(); s.run(None, {"x": X[i % 2:i % 2 + 1]}); lat.append(time.perf_counter() - t)
    np.save(os.path.join(O, f"ref_out_w{w}.npy"), ref); ref.astype("<f4").tofile(os.path.join(O, f"torch_w{w}.f32"))
    res[f"w{w}"] = {"bytes": os.path.getsize(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "출력 모양": list(out.shape),
                    "PyTorch 대비 최대 차": float(np.max(np.abs(out - ref))), "서버 ORT 4스레드 창 1개 초(중앙)": float(np.median(lat))}
json.dump(res, open(os.path.join(O, "export_vap_win.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("VAPWIN", json.dumps(res, ensure_ascii=False))
