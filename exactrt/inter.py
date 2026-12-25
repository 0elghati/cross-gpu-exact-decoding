"""DCVC-RT P-frame coding with an exact entropy branch.

Upstream DMC weights plus a fine-tuned entropy branch (scripts/ft_pframe.py). The temporal prior
reads the previous frame's exact latent state (fixed point yhat before the quant-step multiply),
not the reconstructed features. Encoder, decoder, feature extractor and reconstruction stay
upstream (float/FP16). They only produce y (encoder side) and the picture, never a table index.
"""
import torch

from src.layers.layers import DepthConvBlock
from .fx import FX

G_CH_Y = 128


def attach_temporal(net, temporal, q_temporal=False):
    """Add the new temporal modules (mode 1) to an upstream DMC before loading weights.
    q_temporal: per-(shifted)-qp channel scale on the temporal prior (v2 checkpoints)."""
    net.exact_temporal = temporal
    net.q_temporal = None
    if temporal == 1:
        net.temporal_from_i = DepthConvBlock(256, G_CH_Y * 2)
        net.temporal_from_p = DepthConvBlock(G_CH_Y, G_CH_Y * 2)
        if q_temporal:
            net.q_temporal = torch.nn.Parameter(torch.ones(net.q_feature.shape[0], G_CH_Y * 2, 1, 1))


class ExactInter:
    def __init__(self, net, tables, device, policy=None):
        self.net = net
        self.fa = tables['fa']
        self.fx = FX(tables['lut'], tables['fa'], tables['fw'], tables['lut_range'],
                     tables.get('sig_lut')).to(device)
        self.fx.set_names(net, 'p')
        self.fx.set_policy(net, 'p', policy)  # per-layer weight digits (EXACTRT_WPOLICY or argument)
        self.fx.set_apolicy(net, 'p')  # per-layer GEMM input scales (EXACTRT_APOLICY), hybrid 2 x 2 digits
        self.edges = tables['index_edges'].to(device)
        self.thr = tables['thres_int']
        self.log = None
        mods = [net.hyper_decoder, net.y_prior_fusion, net.y_spatial_prior]
        if net.exact_temporal == 1:
            mods += [net.temporal_from_i, net.temporal_from_p]
        for m in mods:
            self.fx.prepare(m)
        self.q_temporal = None if net.q_temporal is None else self.fx.quantize_param(net.q_temporal)
        self.state, self.kind = None, None

    def set_state(self, state, kind):
        self.state, self.kind = state, kind

    def _index(self, s_w):
        idx = torch.searchsorted(self.edges, s_w.reshape(-1).contiguous().double(), right=True)
        keep = s_w.reshape(-1) > self.thr
        if self.log is not None:
            self.log.append((idx.to(torch.uint8).cpu(), keep.cpu()))
        return idx, keep

    @staticmethod
    def _halves(x):
        a, b = x.chunk(2, 1)
        return a + b

    def _params(self, z_int, yh, yw, qp):
        net = self.net
        hier = self.fx.run(net.hyper_decoder.conv, self.fx.sat(z_int * 2 ** self.fa, 'zhat'))[:, :, :yh, :yw].contiguous()
        return self.fx.run(net.y_prior_fusion.conv, torch.cat((hier, self._temporal(hier, qp)), dim=1))

    def _temporal(self, hier, qp):
        net = self.net
        B, _, H, W = hier.shape
        if net.exact_temporal == 1:
            m = net.temporal_from_i if self.kind == 'i' else net.temporal_from_p
            temporal = self.fx.run(m, self.state)
            if self.q_temporal is not None:
                temporal = self.fx.mul(temporal, self.q_temporal[qp:qp + 1])
            return temporal
        return hier.new_zeros(B, G_CH_Y * 2, H, W)

    def _context(self, qp, need_float=True):
        """ctx for encoder/decoder synthesis (float upstream path here; exact in the loop subclass)."""
        net = self.net
        ctx, _ = net.feature_extractor(net.apply_feature_adaptor(), net.q_feature[qp:qp + 1])
        return ctx

    def _q_dec(self, params):
        return torch.clamp_min(self.fx.to_float(params.chunk(3, 1)[0]), 0.5)

    def _spatial(self, y_hat_0, params):
        return self.fx.run(self.net.y_spatial_prior.conv, torch.cat((y_hat_0, params), dim=1)).chunk(2, 1)

    def _synth(self, y_hat, q_dec, ctx, qp):
        net = self.net
        dtype = next(net.decoder.parameters()).dtype
        y = (self.fx.to_float(y_hat) * q_dec).to(dtype)
        x_hat, feature = net.get_recon_and_feature(y, ctx, net.q_decoder[qp:qp + 1],
                                                   net.q_recon[qp:qp + 1])
        net.add_ref_frame(feature, x_hat)
        self.set_state(y_hat, 'p')
        return x_hat

    def _analysis(self, x, ctx, qp):
        """Encoder transforms (float upstream; exact in the RT16 full-model subclass). Returns y, z."""
        net = self.net
        y = net.encoder(x, ctx, net.q_encoder[qp:qp + 1])
        return y, net.hyper_encoder(net.pad_for_y(y))

    def _scale_y(self, y, q_dec):
        return y.double() / q_dec

    def compress(self, x, qp):
        net, ec = self.net, self.net.entropy_coder
        ctx = self._context(qp)
        y, z = self._analysis(x, ctx, qp)
        z_int = torch.clamp(torch.round(z.double()), -128., 127.)
        _, _, yh, yw = y.shape
        params = self._params(z_int, yh, yw, qp)
        q_dec = self._q_dec(params)
        _, scales, means = params.chunk(3, 1)
        y = self._scale_y(y, q_dec)
        B, C, H, W = means.shape
        m0, m1 = net.get_mask_2x(B, C, H, W, torch.float64, x.device)
        writes = []
        y_hat = None
        for k, m in enumerate((m0, m1)):
            if k:
                scales, means = self._spatial(y_hat, params)
            s_m = scales * m
            yq = torch.round((y - self.fx.to_float(means)) * m)
            yq = torch.clamp(yq * (s_m > self.thr), -128., 127.)
            part = (yq * 2 ** self.fa + means) * m
            y_hat = self.fx.sat(part if k == 0 else y_hat + part, 'yhat')
            writes.append((self._halves(yq), self._halves(s_m)))
        x_hat = self._synth(y_hat, q_dec, ctx, qp)
        self.fx.flush_checks()  # prove exactness before writing the stream

        ec.reset()
        net.bit_estimator_z.encode_z(z_int.to(torch.int8), qp)
        for yq_w, s_w in writes:
            idx, keep = self._index(s_w)
            sym = (yq_w.reshape(-1).long() << 8) + idx
            ec.encode_y(sym[keep].to(torch.int16), net.gaussian_encoder.cdf_group_index)
        ec.flush()
        return {'bit_stream': ec.get_encoded_stream(), 'x_hat': x_hat, 'y_hat': y_hat}

    def decompress(self, bit_stream, sps, qp):
        net, ec = self.net, self.net.entropy_coder
        device = self.edges.device
        ec.set_use_two_entropy_coders(sps['ec_part'] == 1)
        ec.set_stream(bit_stream)
        z_size = net.get_downsampled_shape(sps['height'], sps['width'], 64)
        yh, yw = net.get_downsampled_shape(sps['height'], sps['width'], 16)
        net.bit_estimator_z.decode_z(z_size, qp)
        z_int = net.bit_estimator_z.get_z(z_size, device, torch.float64)
        ctx = self._context(qp, need_float=False)
        params = self._params(z_int, yh, yw, qp)
        q_dec = self._q_dec(params)
        _, scales, means = params.chunk(3, 1)
        B, C, H, W = means.shape
        m0, m1 = net.get_mask_2x(B, C, H, W, torch.float64, device)
        y_hat = None
        for k, m in enumerate((m0, m1)):
            if k:
                scales, means = self._spatial(y_hat, params)
            s_w = self._halves(scales * m)
            idx, keep = self._index(s_w)
            ec.decode_y(idx[keep], net.gaussian_encoder.cdf_group_index)
            yq_w = torch.zeros(s_w.numel(), dtype=torch.float64, device=device)
            if keep.any():
                yq_w[keep] = ec.get_decoded_tensor(device, torch.float64)
            yq = torch.cat([yq_w.view_as(s_w)] * 2, dim=1)
            part = (yq * 2 ** self.fa + means) * m
            y_hat = self.fx.sat(part if k == 0 else y_hat + part, 'yhat')
        x_hat = self._synth(y_hat, q_dec, ctx, qp)
        self.fx.flush_checks()
        return {'x_hat': x_hat, 'y_hat': y_hat}
