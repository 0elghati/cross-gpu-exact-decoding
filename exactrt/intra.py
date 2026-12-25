"""DCVC-RT intra coding with an exact entropy branch.

Same network and weights as upstream DMCI. Only the decoder-side entropy parameters change: they
come from FX (exact fixed point), and the index, skip mask and CDF tables come from shipped integer
tables. Everything that selects a CDF is then a function of the decoded zhat/yhat symbols only,
so any device decodes the stream the encoder wrote. Analysis/synthesis transforms stay float/FP16.
"""
import torch

from .fx import FX


class ExactIntra:
    def __init__(self, net, tables, device, policy=None):
        self.net = net
        self.t = tables
        self.fa = tables['fa']
        self.fx = FX(tables['lut'], tables['fa'], tables['fw'], tables['lut_range'],
                     tables.get('sig_lut')).to(device)
        self.fx.set_names(net, 'i')
        self.fx.set_policy(net, 'i', policy)  # per-layer weight digits (EXACTRT_WPOLICY or argument)
        self.fx.set_apolicy(net, 'i')  # per-layer GEMM input scales (EXACTRT_APOLICY), hybrid 2 x 2 digits
        self.edges = tables['index_edges'].to(device)
        self.thr = tables['thres_int']
        self.log = None  # optional list; receives (index, keep) per coded step
        for m in (net.hyper_dec, net.y_prior_fusion, net.y_spatial_prior_reduction,
                  net.y_spatial_prior_adaptor_1, net.y_spatial_prior_adaptor_2,
                  net.y_spatial_prior_adaptor_3, net.y_spatial_prior):
            self.fx.prepare(m)

    # -- exact parts ------------------------------------------------------------------------
    def _index(self, s_w):
        idx = torch.searchsorted(self.edges, s_w.reshape(-1).contiguous().double(), right=True)
        keep = s_w.reshape(-1) > self.thr
        if self.log is not None:
            self.log.append((idx.to(torch.uint8).cpu(), keep.cpu()))
        return idx, keep

    def _prior(self, z_int, yh, yw):
        p = self.fx.run(self.net.hyper_dec, self.fx.sat(z_int * 2 ** self.fa, 'zhat'))
        p = self.fx.run(self.net.y_prior_fusion, p)
        return p[:, :, :yh, :yw].contiguous()

    def _steps(self, p):
        """Yields (k, scales, means, mask); y_hat must be sent back after each step."""
        net = self.net
        scales, means = p[:, 2:].chunk(2, 1)
        common = self.fx.conv(net.y_spatial_prior_reduction, p)
        B, C, H, W = means.shape
        masks = net.get_mask_4x(B, C, H, W, torch.float64, p.device)
        adaptors = [None, net.y_spatial_prior_adaptor_1, net.y_spatial_prior_adaptor_2,
                    net.y_spatial_prior_adaptor_3]
        y_hat = torch.zeros_like(means)
        for k in range(4):
            if k:
                q = self.fx.run(adaptors[k], torch.cat((y_hat, common), dim=1))
                scales, means = self.fx.run(net.y_spatial_prior, q).chunk(2, 1)
            y_hat = yield k, scales, means, masks[k]

    @staticmethod
    def _quarters(x):
        a, b, c, d = x.chunk(4, 1)
        return (a + b) + (c + d)

    def _q(self, p):
        q_enc, q_dec = (torch.sigmoid(self.fx.to_float(p[:, :2])) * 1.5 + 0.5).chunk(2, 1)
        return q_enc, q_dec

    def _synth(self, y_hat, q_dec, qp):
        net = self.net
        dtype = next(net.dec.parameters()).dtype
        y = (self.fx.to_float(y_hat) * q_dec).to(dtype)
        return net.dec(y, net.q_scale_dec[qp:qp + 1]).clamp_(0, 1)

    def _analysis(self, x, qp):
        """Encoder transforms (float upstream; exact in the RT16 full-model subclass). Returns y, z."""
        net = self.net
        y = net.enc(x, net.q_scale_enc[qp:qp + 1])
        return y, net.hyper_enc(net.pad_for_y(y))

    def _scale_y(self, y, q_enc):
        return y.double() * q_enc

    # -- codec --------------------------------------------------------------------------------
    def compress(self, x, qp):
        net, ec = self.net, self.net.entropy_coder
        y, z = self._analysis(x, qp)
        z_int = torch.clamp(torch.round(z.double()), -128., 127.)
        _, _, yh, yw = y.shape
        p = self._prior(z_int, yh, yw)
        q_enc, q_dec = self._q(p)
        y = self._scale_y(y, q_enc)
        y_hat = None
        writes = []
        gen = self._steps(p)
        k, scales, means, m = next(gen)
        while True:
            s_m = scales * m
            yq = torch.round((y - self.fx.to_float(means)) * m)
            yq = torch.clamp(yq * (s_m > self.thr), -128., 127.)
            y_hat = self.fx.sat((torch.zeros_like(means) if k == 0 else y_hat) + (yq * 2 ** self.fa + means) * m, 'yhat')
            writes.append((self._quarters(yq), self._quarters(s_m)))
            try:
                k, scales, means, m = gen.send(y_hat)
            except StopIteration:
                break
        x_hat = self._synth(y_hat, q_dec, qp)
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
        p = self._prior(z_int, yh, yw)
        _, q_dec = self._q(p)
        gen = self._steps(p)
        k, scales, means, m = next(gen)
        while True:
            s_w = self._quarters(scales * m)
            idx, keep = self._index(s_w)
            ec.decode_y(idx[keep], net.gaussian_encoder.cdf_group_index)
            yq_w = torch.zeros(s_w.numel(), dtype=torch.float64, device=device)
            if keep.any():
                yq_w[keep] = ec.get_decoded_tensor(device, torch.float64)
            yq = torch.cat([yq_w.view_as(s_w)] * 4, dim=1)
            y_hat = self.fx.sat((torch.zeros_like(means) if k == 0 else y_hat) + (yq * 2 ** self.fa + means) * m, 'yhat')
            try:
                k, scales, means, m = gen.send(y_hat)
            except StopIteration:
                break
        x_hat = self._synth(y_hat, q_dec, qp)
        self.fx.flush_checks()
        return {'x_hat': x_hat, 'y_hat': y_hat}
