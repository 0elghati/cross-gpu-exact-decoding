"""DCVC-UF (CVPR 2026) intra + HT-S chunk codec with an exact decoder loop, training-free.

Same decision boundary as exactrt.loop for DCVC-RT: everything that selects a table or is carried
between chunks runs in FX (exact fixed point) with the original weights:
  intra: hyper_dec, prior fusion, spatial prior (scales per step), synthesis (seeds the loop)
  HT-S:  feature_adaptor_i / feature_adaptor_m (recurrent memory) -> feature_extractor (ctx),
         temporal_prior_encoder(memory * q_feature), hyper_decoder, prior fusion (all scales of
         the chunk in one pass), spatial prior (means), decoder -> next reference feature,
         recon_head reset path.
Float: encoder transforms and the 8 display frames of each chunk.

The same code also runs as a plain float mirror of upstream's fused CUDA path (FloatOps), which
is used to check RD against upstream and to show the float cross-device failure.
Pixel values follow DCVC-UF: x - 0.5, clamp to [-0.5, 0.5].
"""
import torch
import torch.nn.functional as F

from .fx import FX


class FXOps:
    exact = True

    def __init__(self, t, device):
        self.fx = FX(t['lut'], t['fa'], t['fw'], t['lut_range']).to(device)
        self.fa, self.thr = t['fa'], t['thres_int']
        self.edges = t['index_edges'].to(device)
        self.pcache = {}

    def flush(self):
        self.fx.flush_checks()

    def policy(self, net, tag):
        """Names, per-layer weight digits (EXACTRT_WPOLICY) and GEMM input scales (EXACTRT_APOLICY) for net.
        Must run before prepare()."""
        self.fx.set_names(net, tag)
        self.fx.set_policy(net, tag)
        self.fx.set_apolicy(net, tag)

    def prepare(self, *mods, params=()):
        """Quantize module weights and per-qp parameters now, from FP32 (before any .half())."""
        for m in mods:
            self.fx.prepare(m)
        for p in params:
            self.pcache[id(p)] = self.fx.quantize_param(p)

    def param(self, p, qp):
        if id(p) not in self.pcache:
            self.pcache[id(p)] = self.fx.quantize_param(p)
        return self.pcache[id(p)][qp].view(1, -1, 1, 1)

    run = property(lambda s: s.fx.run)
    conv = property(lambda s: s.fx.conv)
    mulp = property(lambda s: s.fx.mul)
    mula = property(lambda s: s.fx.mul_aa)

    def enter(self, z):
        return z.double() * 2 ** self.fa

    def sym(self, q):
        return q * 2 ** self.fa

    def val(self, x):
        return self.fx.to_float(x)

    def clamp(self, x, lo, hi):
        return torch.clamp(self.fx._x(x), int(lo * 2 ** self.fa), int(hi * 2 ** self.fa))

    def clamp_min(self, x, lo):
        return torch.clamp_min(self.fx._x(x), int(lo * 2 ** self.fa))

    def index(self, s):
        s = s.reshape(-1).contiguous().double()  # exact: integer values < 2^53
        return torch.searchsorted(self.edges, s, right=True), s > self.thr


class FloatOps:
    """Upstream-style float arithmetic in the network dtype (index from float log, like build_index)."""
    exact = False

    def __init__(self, thres, dtype):
        import math
        self.thres, self.dtype = thres, dtype
        self.lmin, self.recip = math.log(0.11), 127 / (math.log(16.0) - math.log(0.11))

    def prepare(self, *mods, params=()):
        pass

    def flush(self):
        pass

    def param(self, p, qp):
        return p[qp].view(1, -1, 1, 1).to(self.dtype)

    def run(self, m, x):
        if type(m).__name__ == 'SpatialPriorAdaptor':  # takes (x1, x2); we pass cat(x1, x2)
            return type(m).__mro__[1].forward(m, x)
        return m(x)

    def conv(self, m, x):
        return m(x)

    def mulp(self, x, p):
        return x * p

    def mula(self, a, b):
        return a * b

    def enter(self, z):
        return z.to(self.dtype)

    def sym(self, q):
        return q.to(self.dtype)

    def val(self, x):
        return x.double()

    def clamp(self, x, lo, hi):
        return torch.clamp(x, lo, hi)

    def clamp_min(self, x, lo):
        return torch.clamp_min(x, lo)

    def index(self, s):
        s = s.reshape(-1).float()
        idx = ((torch.log(s.clamp(0.11, 16.0)) - self.lmin) * self.recip).to(torch.uint8).long()
        return idx, s > self.thres


def _cast(ops, x):
    return x if ops.exact else x.to(ops.dtype)


class UFIntra:
    def __init__(self, net, ops, coder, groups):
        self.net, self.ops, self.ec, (self.gy, self.gz) = net, ops, coder, groups
        if hasattr(ops, 'policy'):
            ops.policy(net, 'i')
        ops.prepare(net.hyper_dec, net.y_prior_fusion, net.y_spatial_prior_reduction,
                    net.y_spatial_prior_adaptor_1, net.y_spatial_prior_adaptor_2,
                    net.y_spatial_prior_adaptor_3, net.y_spatial_prior, net.dec,
                    params=(net.q_scale_y_dec, net.q_scale_dec))
        self.log = []

    def _prior(self, z_int, yh, yw):
        o, n = self.ops, self.net
        p = o.run(n.y_prior_fusion.conv, o.run(n.hyper_dec.conv, o.enter(z_int)))
        return p[:, :, :yh, :yw].contiguous()

    def _scales_means(self, p, k, y_hat, common):
        o, n = self.ops, self.net
        if k == 0:
            return p.chunk(2, 1)
        a = (n.y_spatial_prior_adaptor_1, n.y_spatial_prior_adaptor_2, n.y_spatial_prior_adaptor_3)[k - 1]
        return o.run(n.y_spatial_prior.conv, o.run(a, torch.cat((y_hat, common), 1))).chunk(2, 1)

    def _synth(self, y_hat, qp):
        o, n = self.ops, self.net
        y = o.mulp(y_hat, o.param(n.q_scale_y_dec, qp))
        out = o.mulp(o.run(n.dec.dec_1, y), o.param(n.q_scale_dec, qp))
        return o.clamp(F.pixel_shuffle(o.run(n.dec.dec_2, out), 8), -0.5, 0.5)

    def compress(self, x, qp):
        o, n, ec = self.ops, self.net, self.ec
        y = n.enc(x, n.q_scale_enc[qp].view(1, -1, 1, 1))
        yp = F.pad(y, (0, (-y.shape[3]) % 4, 0, (-y.shape[2]) % 4), mode='replicate')  # as upstream pad_for_y
        z_int = torch.clamp(torch.round(n.hyper_enc(yp).double()), -128., 127.)
        _, _, yh, yw = y.shape
        p = self._prior(z_int, yh, yw)
        common = o.conv(n.y_spatial_prior_reduction, p)
        y = y.double() * n.q_scale_y_enc[qp].view(1, -1, 1, 1).double()
        masks = [m.double() if o.exact else m.to(o.dtype) for m in n.get_mask_4x(*y.shape, y.device)]
        y_hat, writes = None, []
        for k, m in enumerate(masks):
            scales, means = self._scales_means(p, k, y_hat, common)
            s_m = scales * m
            idx, keep = o.index(s_m)
            yq = torch.round((y - o.val(means)) * m)
            yq = torch.clamp(yq * keep.view_as(yq), -128., 127.)
            part = (o.sym(_cast(o, yq)) + means) * m
            y_hat = part if k == 0 else y_hat + part
            writes.append((yq, idx, keep))
            self.log.append((idx.to(torch.uint8).cpu(), keep.cpu()))
        frame = self._synth(y_hat, qp)
        self.ops.flush()
        ec.reset()
        ec.encode_z(z_int.to(torch.int8), self.gz, qp * n.bit_estimator_z.channel, z_int.shape[2] * z_int.shape[3])
        for yq, idx, keep in writes:
            ec.encode_y(((yq.reshape(-1).long() << 8) + idx)[keep], self.gy)
        ec.flush()
        return ec.stream(), frame, y_hat

    def decompress(self, stream, qp, H, W):
        o, n, ec = self.ops, self.net, self.ec
        dev = n.q_scale_dec.device
        ec.set_stream(stream)
        zh, zw = (H + 63) // 64, (W + 63) // 64
        C = n.bit_estimator_z.channel
        ec.decode_z(C * zh * zw, self.gz, qp * C, zh * zw)
        z_int = ec.decoded(dev, torch.float64).view(1, C, zh, zw)
        yh, yw = (H + 15) // 16, (W + 15) // 16
        p = self._prior(z_int, yh, yw)
        common = o.conv(n.y_spatial_prior_reduction, p)
        y_hat = None
        for k in range(4):
            scales, means = self._scales_means(p, k, y_hat, common)
            m = n.get_mask_4x(*means.shape, dev)[k]
            m = m.double() if o.exact else m.to(o.dtype)
            idx, keep = o.index(scales * m)
            self.log.append((idx.to(torch.uint8).cpu(), keep.cpu()))
            ec.decode_y(idx[keep], self.gy)
            yq = torch.zeros(keep.numel(), dtype=torch.float64, device=dev)
            if keep.any():
                yq[keep] = ec.decoded(dev, torch.float64)
            part = (o.sym(_cast(o, yq.view_as(means))) + means) * m
            y_hat = part if k == 0 else y_hat + part
        frame = self._synth(y_hat, qp)
        self.ops.flush()
        return frame, y_hat


class UFInter:
    """DCVC-UF HT-S: one latent per chunk of 8 frames, recurrent feature memory across chunks."""

    def __init__(self, net, ops, coder, groups):
        self.net, self.ops, self.ec, (self.gy, self.gz) = net, ops, coder, groups
        if hasattr(ops, 'policy'):
            ops.policy(net, 'p')
        ops.prepare(net.feature_adaptor_i, net.feature_adaptor_m, net.feature_extractor,
                    net.temporal_prior_encoder, net.hyper_decoder, net.y_prior_fusion,
                    net.y_spatial_prior_reduction, net.y_spatial_prior_adaptor_1,
                    net.y_spatial_prior_adaptor_2, net.y_spatial_prior_adaptor_3, net.y_spatial_prior,
                    net.decoder, net.recon_head, params=(net.q_feature, net.q_decoder))
        self.ref = self.memory = self.ctx = None
        self.log = []
        # EXACTRT_COMPILE_FLOAT=1: torch.compile the float-only parts (display recon_head; encoder with
        # EXACTRT_COMPILE_FLOAT=2). They never feed a table index or the carried reference, so exactness is
        # unaffected; the encoder variant changes y and therefore the bitstream (still decodable bit-exactly).
        import os
        lvl = int(os.environ.get('EXACTRT_COMPILE_FLOAT', '0'))
        self.recon_head = torch.compile(net.recon_head) if lvl >= 1 else net.recon_head
        # EXACTRT_UF_DISPLAY=proxy: upstream's fused CUTLASS display network instead (exactrt.uf_display; FP16 only).
        # Display only, so exactness is unaffected; the pictures differ from the PyTorch display by FP16 rounding.
        if os.environ.get('EXACTRT_UF_DISPLAY') == 'proxy':
            from .uf_display import LazyReconProxy
            self.recon_head = LazyReconProxy(net.recon_head)
        self.encoder = torch.compile(net.encoder) if lvl >= 2 else net.encoder

    def set_ref_frame(self, frame):
        self.ref, self.memory, self.ctx = F.pixel_unshuffle(frame, 8), None, None

    def _adapt(self):
        o, n = self.ops, self.net
        if self.memory is None:
            self.memory = o.run(n.feature_adaptor_i.conv, self.ref)
        else:
            self.memory = o.run(n.feature_adaptor_m.conv, torch.cat((self.memory, self.ref), 1))
        self.ctx = o.run(n.feature_extractor.conv, self.memory)

    def _params(self, z_int, qp, H, W):
        o, n = self.ops, self.net
        temporal = o.run(n.temporal_prior_encoder.conv, o.mulp(self.memory, o.param(n.q_feature, qp)))
        hier = o.run(n.hyper_decoder.conv, o.enter(z_int))[:, :, :temporal.shape[2], :temporal.shape[3]]
        params = o.run(n.y_prior_fusion.conv, torch.cat((hier.contiguous(), temporal), 1))
        qd, scales, means = params.chunk(3, 1)
        return params, o.clamp_min(qd, 0.5), scales, means

    def _means(self, k, y_hat, reduced):
        o, n = self.ops, self.net
        a = (n.y_spatial_prior_adaptor_1, n.y_spatial_prior_adaptor_2, n.y_spatial_prior_adaptor_3)[k - 1]
        return o.run(n.y_spatial_prior.conv, o.run(a, torch.cat((y_hat, reduced), 1)))

    def _finish(self, y_hat, q_dec, qp, reset):
        o, n = self.ops, self.net
        feat = o.run(n.decoder.up, o.mula(y_hat, q_dec))
        feat = o.run(n.decoder.conv1, torch.cat((feat, self.ctx), 1))
        feat = o.mulp(feat, o.param(n.q_decoder, qp))
        dtype = next(n.decoder.parameters()).dtype
        frames = self.recon_head(o.val(feat).to(dtype) if o.exact else feat)  # display only
        if reset:
            self.ref = o.run(n.recon_head.conv2[-1], o.run(n.recon_head.conv1[-1], feat))
            self.memory = None
        else:
            self.ref = feat
        return frames

    def compress(self, x, qp, reset):
        o, n, ec = self.ops, self.net, self.ec
        self._adapt()
        dtype = next(n.encoder.parameters()).dtype
        ctx = o.val(self.ctx).to(dtype) if o.exact else self.ctx
        y = self.encoder(x, ctx, n.q_encoder[qp].view(1, -1, 1, 1))
        yp = F.pad(y, (0, (-y.shape[3]) % 4, 0, (-y.shape[2]) % 4), mode='replicate')
        z_int = torch.clamp(torch.round(n.hyper_encoder(yp).double()), -128., 127.)
        params, q_dec, scales, means = self._params(z_int, qp, *y.shape[2:])
        idx, keep = o.index(scales)
        self.log.append((idx.to(torch.uint8).cpu(), keep.cpu()))
        y = y.double() / o.val(q_dec)
        reduced = o.conv(n.y_spatial_prior_reduction, params)
        masks = [m.double() if o.exact else m.to(o.dtype) for m in n.get_mask_4x(*y.shape, y.device)]
        y_hat, yq_all = None, torch.zeros_like(y)
        for k, m in enumerate(masks):
            if k:
                means = self._means(k, y_hat, reduced)
            yq = torch.round((y - o.val(means)) * m)
            yq = torch.clamp(yq * keep.view_as(yq), -128., 127.)
            yq_all = yq_all + yq
            part = (o.sym(_cast(o, yq)) + means) * m
            y_hat = part if k == 0 else y_hat + part
        frames = self._finish(y_hat, q_dec, qp, reset)
        self.ops.flush()
        ec.reset()
        ec.encode_z(z_int.to(torch.int8), self.gz, qp * n.bit_estimator_z.channel, z_int.shape[2] * z_int.shape[3])
        ec.encode_y(((yq_all.reshape(-1).long() << 8) + idx)[keep], self.gy)
        ec.flush()
        return ec.stream(), frames, y_hat

    def decompress(self, stream, qp, H, W, reset):
        o, n, ec = self.ops, self.net, self.ec
        dev = n.q_decoder.device
        ec.set_stream(stream)
        zh, zw = (H + 63) // 64, (W + 63) // 64
        C = n.bit_estimator_z.channel
        ec.decode_z(C * zh * zw, self.gz, qp * C, zh * zw)
        z_int = ec.decoded(dev, torch.float64).view(1, C, zh, zw)
        self._adapt()
        params, q_dec, scales, means = self._params(z_int, qp, (H + 15) // 16, (W + 15) // 16)
        idx, keep = o.index(scales)
        self.log.append((idx.to(torch.uint8).cpu(), keep.cpu()))
        ec.decode_y(idx[keep], self.gy)
        yq_all = torch.zeros(keep.numel(), dtype=torch.float64, device=dev)
        if keep.any():
            yq_all[keep] = ec.decoded(dev, torch.float64)
        yq_all = yq_all.view_as(scales)
        reduced = o.conv(n.y_spatial_prior_reduction, params)
        y_hat = None
        for k, m in enumerate(n.get_mask_4x(*scales.shape, dev)):
            m = m.double() if o.exact else m.to(o.dtype)
            if k:
                means = self._means(k, y_hat, reduced)
            part = (o.sym(_cast(o, yq_all * m)) + means) * m
            y_hat = part if k == 0 else y_hat + part
        frames = self._finish(y_hat, q_dec, qp, reset)
        self.ops.flush()
        return frames, y_hat
