# -*- coding: utf-8 -*-
"""vap_stream — 적응 VAP(VapGPT) 증분(상태 저장) 실행기.
연구 창 하나(20초 = 320,000표본 · 두 채널)를 표본 덩어리로 받아, 수용 영역이 다 들어온(확정된) 프레임만 계산해 상태에 넣고 내보낸다.
  CPC 합성곱 5층(양쪽 패딩): 출력 i 는 원 입력 [i·s − p, i·s − p + k − 1] 이 다 들어왔을 때만 계산 · 창 끝(finish)에서만 오른쪽 0 패딩을 확정.
  ChannelNorm·ReLU(프레임별) → LSTM((h, c) 이어 감 · keepHidden=False · reverse=False 확인) → 인과 합성곱(왼쪽 4)·LayerNorm·GELU → 50Hz.
  채널별 GPT 1층 · 스테레오 GPT 3층: self/교차 attention K·V 캐시 · 마스크 = 원 모듈 get_alibi_mask(1000) 의 해당 행·열(원 계산과 같은 값).
  두 순서: 스테레오 층은 두 탑이 같은 가중치라 순서 1 = 순서 0 의 탑 출력 교환 · Combinator·vap_head·p_now 만 순서별.
원 라이브러리·가중치 수정 없음 · eval · no_grad · float32.
"""
import numpy as np
import torch
import torch.nn.functional as F

WIN = 320000  # 20초 × 16kHz
T50 = 1000


class SConv:
    """확정 출력만 내는 1차원 합성곱(원 Conv1d 가중치 · 패딩은 창 시작 왼쪽 p_l · 창 끝 오른쪽 p_r)."""

    def __init__(self, weight, bias, k, s, pl, pr, post=None):
        self.w, self.b, self.k, self.s, self.pl, self.pr, self.post = weight, bias, k, s, pl, pr, post
        self.buf = None; self.off = 0; self.n_in = 0; self.n_out = 0; self.done = False

    def push(self, x):
        self.buf = x if self.buf is None else torch.cat([self.buf, x], dim=-1); self.n_in += x.shape[-1]
        return self._emit()

    def finish(self):
        self.done = True; return self._emit()

    def _emit(self):
        if self.done:
            nr = (self.n_in + self.pl + self.pr - self.k) // self.s + 1
        else:
            nr = (self.n_in - self.k + self.pl) // self.s + 1 if self.n_in - self.k + self.pl >= 0 else 0
        if nr <= self.n_out:
            return None
        a = self.n_out * self.s - self.pl; e = (nr - 1) * self.s - self.pl + self.k
        lo, hi = max(a, 0), min(e, self.n_in)
        seg = self.buf[..., lo - self.off:hi - self.off] if hi > lo else self.buf[..., :0]
        lz, rz = lo - a, e - hi
        if lz or rz:
            seg = F.pad(seg, (lz, rz))
        y = F.conv1d(seg, self.w, self.b, stride=self.s)
        self.n_out = nr
        keep = self.n_out * self.s - self.pl  # 다음 출력의 첫 입력 위치
        if keep > self.off and self.buf is not None:
            cut = min(keep, self.n_in) - self.off
            if cut > 0:
                self.buf = self.buf[..., cut:]; self.off += cut
        return self.post(y) if self.post is not None else y


class ChannelEncoder:
    """한 채널: 원음 → 50Hz 표현(EncoderCPC 와 같은 식)."""

    def __init__(self, enc):
        ge = enc.encoder.gEncoder; ar = enc.encoder.gAR; ds = enc.downsample
        assert ar.keepHidden is False and ar.reverse is False
        self.lstm = ar.baseNet; self.state = None
        def mk(conv, norm):
            return SConv(conv.weight, conv.bias, conv.kernel_size[0], conv.stride[0], conv.padding[0], conv.padding[0], post=lambda y, n=norm: F.relu(n(y)))
        self.convs = [mk(ge.conv0, ge.batchNorm0), mk(ge.conv1, ge.batchNorm1), mk(ge.conv2, ge.batchNorm2), mk(ge.conv3, ge.batchNorm3), mk(ge.conv4, ge.batchNorm4)]
        cc, ln, act = ds[1], ds[2], ds[3]
        assert cc.padding == (0,) and cc.pad.padding == (cc.kernel_size[0] - 1, 0)
        self.down = SConv(cc.weight, cc.bias, cc.kernel_size[0], cc.stride[0], cc.kernel_size[0] - 1, 0, post=lambda y: act(ln(y)))

    def _run(self, y, finish):
        for c in self.convs:
            parts = []
            if y is not None and y.shape[-1] > 0:
                r = c.push(y)
                if r is not None: parts.append(r)
            if finish:
                r = c.finish()
                if r is not None: parts.append(r)
            y = torch.cat(parts, -1) if parts else None
        parts = []
        if y is not None and y.shape[-1] > 0:
            o, self.state = self.lstm(y.transpose(1, 2), self.state); r = self.down.push(o.transpose(1, 2).contiguous())
            if r is not None: parts.append(r)
        if finish:
            r = self.down.finish()
            if r is not None: parts.append(r)
        z = torch.cat(parts, -1) if parts else None
        return None if z is None or z.shape[-1] == 0 else z.transpose(1, 2).contiguous()  # (1, n, 256)

    def push(self, x):
        return self._run(x, False)

    def finish(self):
        return self._run(None, True)


def _attn(mha, q_in, kv_new, cache, pos0, mask_full):
    k = mha.unstack_heads(mha.key(kv_new)); v = mha.unstack_heads(mha.value(kv_new))
    cache["k"] = k if cache.get("k") is None else torch.cat([cache["k"], k], 2); cache["v"] = v if cache.get("v") is None else torch.cat([cache["v"], v], 2)
    q = mha.unstack_heads(mha.query(q_in)); n = q.shape[2]; K, V = cache["k"], cache["v"]; Tk = K.shape[2]
    att = mha.get_scores(q, K) * mha.scale
    att = att + mask_full[..., pos0:pos0 + n, :Tk]
    att = F.softmax(att, dim=-1)
    y = mha.stack_heads(att @ V)
    return mha.proj(y)


def _tower(layer, x, src, cs, cc, pos0, mself, mcross):
    z = layer.ln_self_attn(x); x = x + _attn(layer.mha, z, z, cs, pos0, mself)
    if src is not None:
        z = layer.ln_src_attn(x); x = x + _attn(layer.mha_cross, z, src, cc, pos0, mcross)
    return x + layer.ffnetwork(layer.ln_ffnetwork(x))


class VapWindow:
    """연구 창 하나(두 채널 a·b). feed(a, b) → 새 확정 프레임 [(j0, p0, p1)] · finish() 는 창 끝(또는 EOF 뒤 20초까지 0 채움)."""

    def __init__(self, model, dtype=torch.float32):
        self.dt = dtype; self.np_dt = np.float64 if dtype == torch.float64 else np.float32
        self.m = model; self.ea = ChannelEncoder(model.encoder); self.eb = ChannelEncoder(model.encoder); self.n_fed = 0; self.pos = 0
        L = model.ar_channel.layers[0]; dev, dt = "cpu", dtype
        self.mk = {}
        for name, mod in [("ch", L.mha)] + [(f"st{i}s", l.mha) for i, l in enumerate(model.ar.layers)] + [(f"st{i}c", l.mha_cross) for i, l in enumerate(model.ar.layers)]:
            self.mk[name] = mod.get_alibi_mask(T50, device=dev, dtype=dt)
        self.cch = [{}, {}]; self.cst = [[{}, {}, {}, {}] for _ in model.ar.layers]

    @torch.no_grad()
    def _frames(self, za, zb):
        if za is None and zb is None:
            return None
        assert za is not None and zb is not None and za.shape[1] == zb.shape[1]
        p0 = self.pos; L = self.m.ar_channel.layers[0]
        xa = _tower(L, za, None, self.cch[0], None, p0, self.mk["ch"], None); xb = _tower(L, zb, None, self.cch[1], None, p0, self.mk["ch"], None)
        for i, l in enumerate(self.m.ar.layers):
            c = self.cst[i]
            ya = _tower(l, xa, xb, c[0], c[1], p0, self.mk[f"st{i}s"], self.mk[f"st{i}c"]); yb = _tower(l, xb, xa, c[2], c[3], p0, self.mk[f"st{i}s"], self.mk[f"st{i}c"])
            xa, xb = ya, yb
        out = []
        for X1, X2 in ((xa, xb), (xb, xa)):
            logits = self.m.vap_head(self.m.ar.combinator(X1, X2)); probs = logits.softmax(dim=-1)
            out.append(self.m.objective.probs_next_speaker_aggregate(probs, from_bin=0, to_bin=1)[0, :, 1].numpy().astype(self.np_dt))
        self.pos += za.shape[1]
        return (p0, out[0], out[1])

    @torch.no_grad()
    def feed(self, a, b):
        assert len(a) == len(b) and self.n_fed + len(a) <= WIN
        self.n_fed += len(a)
        za = self.ea.push(torch.from_numpy(np.ascontiguousarray(a, dtype=self.np_dt))[None, None]); zb = self.eb.push(torch.from_numpy(np.ascontiguousarray(b, dtype=self.np_dt))[None, None])
        return self._frames(za, zb)

    @torch.no_grad()
    def finish(self):
        """EOF 또는 창 끝: 남은 길이를 0 으로 채워 20초를 만들고(참조 np.pad 와 같음) 남은 프레임을 확정한다."""
        out = []
        if self.n_fed < WIN:
            z = np.zeros(WIN - self.n_fed, self.np_dt); r = self.feed(z, z)
            if r is not None:
                out.append(r)
        za = self.ea.finish(); zb = self.eb.finish(); r = self._frames(za, zb)
        if r is not None:
            out.append(r)
        assert self.pos == T50, self.pos
        return out
