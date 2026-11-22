O=/srv/phd_exp/posthoc_stream_phone_20261117
docker run --rm -v $O:/o --entrypoint python3 phd-vap1-snap:20261104 -c "
import numpy as np
x=np.load('/o/step_in.npy').astype('<f4'); print(x.shape); x.tofile('/o/step_in.f32')
r=np.load('/o/step_ref_w0.npy').astype('<f4'); print(r.shape); r.tofile('/o/step_ref_w0.f32')"
ls -la $O/*.f32; sha256sum $O/*.onnx $O/*.f32
