"""Exact decoder feature loop for DCVC-RT: training-free, original upstream weights.

Everything the decoder carries from frame to frame, and everything that feeds a table index, runs in
FX (exact fixed point):
  I-frame:  entropy branch + synthesis (its frame seeds feature_adaptor_i)
  P-frame:  feature_adaptor_i/p -> feature_extractor -> ctx, ctx_t;
            temporal_prior_encoder(ctx_t) + entropy branch; decoder(yhat, ctx) -> reference feature
Float/FP16 remains only where nothing comes back: the encoder transforms (they only choose y)
and P-frame display pictures (recon_generation_net), except at feature-adaptor resets where the
recon re-enters the loop and is exact too.
"""
import torch
import torch.nn.functional as F

from .intra import ExactIntra
from .inter import ExactInter


class EntropyOnlyInter(ExactInter):
    """Ablation: exact entropy branch (same tables, same FX arithmetic) but the feature loop stays
    upstream float. The temporal prior encoder runs in FX on a fixed-point copy of the float ctx_t,
    so any float drift in the loop can still move an index. Pair it with ExactIntra (float synthesis)."""

    def __init__(self, net, tables, device):
        net.exact_temporal, net.q_temporal = 'entropy_only', None
        super().__init__(net, tables, device)
        self.fx.prepare(net.temporal_prior_encoder)
        self.ctx_t = None

    def _context(self, qp, need_float=True):
        net = self.net
        ctx, self.ctx_t = net.feature_extractor(net.apply_feature_adaptor(), net.q_feature[qp:qp + 1])
        return ctx

    def _temporal(self, hier, qp):
        return self.fx.run(self.net.temporal_prior_encoder, self.fx.from_float(self.ctx_t))


class LoopIntra(ExactIntra):
    def __init__(self, net, tables, device, policy=None):
        super().__init__(net, tables, device, policy)
        assert self.fx.sig_lut is not None, 'tables need sig_lut (rebuild with exactrt.tables.build)'
        self.fx.prepare(net.dec)
        self.q_scale_dec = self.fx.quantize_param(net.q_scale_dec)
        self.frame_int = None

    def _q(self, p):
        """q_enc stays float (encoder only); q_dec is exact: sigmoid LUT * 1.5 + 0.5."""
        q_enc = torch.sigmoid(self.fx.to_float(p[:, :1])) * 1.5 + 0.5
        q_dec = torch.floor(1.5 * self.fx.sigmoid(p[:, 1:2]) + 0.5 * 2 ** self.fa + 0.5)
        return q_enc, q_dec

    def _synth(self, y_hat, q_dec, qp):
        fx, dec = self.fx, self.net.dec
        out = fx.run(dec.dec_1, fx.mul_aa(y_hat, q_dec))
        out = fx.run(dec.dec_2, fx.mul(out, self.q_scale_dec[qp:qp + 1]))
        self.frame_int = fx.clamp01(F.pixel_shuffle(out, 8))
        return fx.to_dtype(self.frame_int, next(dec.parameters()).dtype)


class LoopInter(ExactInter):
    def __init__(self, net, tables, device, policy=None):
        net.exact_temporal, net.q_temporal = 'loop', None
        super().__init__(net, tables, device, policy)
        for m in (net.feature_adaptor_i, net.feature_adaptor_p, net.feature_extractor,
                  net.temporal_prior_encoder, net.decoder, net.recon_generation_net):
            self.fx.prepare(m)
        q = self.fx.quantize_param
        self.q_feature, self.q_decoder, self.q_recon = q(net.q_feature), q(net.q_decoder), q(net.q_recon)
        self.ref_frame = self.ref_feature = None  # exact fixed point
        self.ctx_int = self.ctx_t = None

    def set_ref_frame(self, frame_int):
        self.ref_frame, self.ref_feature = frame_int, None

    def reset_to_frame(self, last_qp):
        """Upstream reset_interval: rebuild the reference from a picture (exact recon here)."""
        if self.ref_frame is None:
            fx, r = self.fx, self.net.recon_generation_net
            out = fx.mul(fx.run(r.conv, self.ref_feature), self.q_recon[last_qp:last_qp + 1])
            self.ref_frame = fx.clamp01(F.pixel_shuffle(fx.conv(r.head, out), 8))
        self.ref_feature = None

    def _context(self, qp, need_float=True):
        fx, net = self.fx, self.net
        if self.ref_feature is None:
            f = fx.run(net.feature_adaptor_i, F.pixel_unshuffle(self.ref_frame, 8))
        else:
            f = fx.conv(net.feature_adaptor_p, self.ref_feature)
        x1 = fx.run(net.feature_extractor.conv1, f)
        self.ctx_t = fx.mul(x1, self.q_feature[qp:qp + 1])
        self.ctx_int = fx.run(net.feature_extractor.conv2, x1)
        if not need_float:  # the decoder uses ctx_int only; the float copy feeds the encoder
            return None
        return fx.to_dtype(self.ctx_int, next(net.decoder.parameters()).dtype)

    def _temporal(self, hier, qp):
        return self.fx.run(self.net.temporal_prior_encoder, self.ctx_t)

    def _synth(self, y_hat, q_dec, ctx, qp):
        fx, net = self.fx, self.net
        d = net.decoder
        feat = fx.run(d.up, fx.mul_aa(y_hat, q_dec * 2 ** self.fa))  # q_dec is an exact float64 here
        feat = fx.run(d.conv1, torch.cat((feat, self.ctx_int), dim=1))
        feat = fx.mul(fx.conv(d.conv2, feat), self.q_decoder[qp:qp + 1])
        self.ref_feature, self.ref_frame = feat, None
        dtype = next(net.decoder.parameters()).dtype
        return net.recon_generation_net(fx.to_dtype(feat, dtype), net.q_recon[qp:qp + 1])
