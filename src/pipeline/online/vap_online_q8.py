# -*- coding: utf-8 -*-
"""vap_online_q8 — VAP 8비트 경량판 감싸개: 원 `vap_online.py` 를 **같은 코드로** 실행하고 VAP 생성자만 감싸 Linear 층을 8비트 동적 양자화한다.
사용(phd-vap1-snap · CPU): Q8=1|0 python3 vap_online_q8.py <vap_online.py 경로> /work /pkg S2 <ds.jsonl> <조각 목록 json> <출력 npz 폴더> cpu
  Q8=0 이면 양자화하지 않는다(감싸개 무변경 QA 용). 산출 npz 는 원 스크립트가 쓰고, 감싸개는 <출력 폴더>/_q8_<목록 이름>.json 에 양자화 identity 를 남긴다.
양자화: torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8) · 엔진 fbgemm · 합성곱 · 그 밖 층은 float32 그대로.
정규 모델 해시: state_dict 를 키 순으로 돌며 양자화 텐서는 (int_repr bytes · scale · zero_point · 축) · 일반 텐서는 bytes · dtype · shape 를 이어 sha256."""
import sys, os, json, hashlib, runpy
VO = sys.argv[1]; ARGS = sys.argv[2:]; Q8 = os.environ.get("Q8", "1") == "1"
sys.path.insert(0, ARGS[1])  # /pkg
import torch  # noqa: E402
import turnjudge.vap_adapter as va  # noqa: E402
INFO = {"Q8": Q8, "vap_online sha256": hashlib.sha256(open(VO, "rb").read()).hexdigest(), "감싸개 sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "torch": torch.__version__}
def canon_model(m):
    h = hashlib.sha256()
    def add(k, v):
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            if v.is_quantized:
                h.update(b"Q" + str(v.dtype).encode() + str(tuple(v.shape)).encode() + v.int_repr().contiguous().numpy().tobytes())
                if v.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric): h.update(repr((float(v.q_scale()), int(v.q_zero_point()))).encode())
                else: h.update(v.q_per_channel_scales().numpy().tobytes() + v.q_per_channel_zero_points().numpy().tobytes() + str(v.q_per_channel_axis()).encode())
            else: h.update(b"T" + str(v.dtype).encode() + str(tuple(v.shape)).encode() + v.detach().contiguous().cpu().numpy().tobytes())
        elif isinstance(v, (tuple, list)):
            for i, x in enumerate(v): add(f"{k}[{i}]", x)
        elif v is None: h.update(b"N")
        else: h.update(repr(v).encode())
    sd = m.state_dict()
    for k in sorted(sd): add(k, sd[k])
    return h.hexdigest()
class QVAP(va.VAP):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        m = self.model; INFO["float 매개변수"] = int(sum(p.numel() for p in m.parameters()))
        INFO["Linear 매개변수"] = int(sum(p.numel() for mod in m.modules() if isinstance(mod, torch.nn.Linear) for p in mod.parameters(recurse=False)))
        INFO["float 모델 해시"] = canon_model(m)
        if Q8:
            torch.backends.quantized.engine = "fbgemm"
            qm = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8).eval()
            INFO["엔진"] = torch.backends.quantized.engine; INFO["양자화 모듈"] = sorted({type(x).__name__ for x in qm.modules() if type(x).__module__.startswith("torch.ao.nn.quantized")})
            INFO["양자화 모듈 수"] = sum(1 for x in qm.modules() if type(x).__module__.startswith("torch.ao.nn.quantized") and type(x).__name__ == "Linear")
            INFO["q8 모델 해시"] = canon_model(qm)
            import io; b = io.BytesIO(); torch.save(qm.state_dict(), b); INFO["q8 직렬화 바이트"] = len(b.getvalue())
            b2 = io.BytesIO(); torch.save(m.state_dict(), b2); INFO["float 직렬화 바이트"] = len(b2.getvalue())
            self.model = qm
va.VAP = QVAP
sys.argv = [VO] + ARGS
try: runpy.run_path(VO, run_name="__main__")
finally:
    OUTD, LIST = ARGS[5], ARGS[4]; os.makedirs(OUTD, exist_ok=True)
    json.dump(INFO, open(f"{OUTD}/_q8_{os.path.splitext(os.path.basename(LIST))[0]}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("VAPQ8DONE", json.dumps({k: INFO.get(k) for k in ("Q8", "q8 모델 해시", "양자화 모듈 수", "q8 직렬화 바이트", "float 직렬화 바이트")}, ensure_ascii=False), flush=True)
