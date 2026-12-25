"""Full-model re-implementation of DCVC-RT's int16 mode (arXiv 2502.20762, Sec. 4.5 and App. B.4).

The paper's Alg. 1 quantizes only the input frame from float and runs "the remaining layers" on int16, so this
variant runs every network in FX at the RT16 format (EXACTRT_RT16=1, fa 9 / fw 13, saturating int16), on top of the
exact decoder loop: also the encoder transforms (I: enc, hyper_enc; P: encoder, hyper_encoder), the encoder quant
steps, and the P-frame display picture (recon_generation_net). Unspecified by the paper and chosen here:
round half up everywhere; y * q_enc (I) and y / q_dec (P) are rounded to the activation grid and saturated;
z is rounded to the nearest integer (half up) from its int16 value. The encoder side does not affect decodability,
only the rate and PSNR; the decoder side is the same exact loop as LoopIntra / LoopInter in this format.
"""
import torch
import torch.nn.functional as F

from .loop import LoopIntra, LoopInter


def _pad_y(net, y):
    """net.pad_for_y on an integer tensor: replicate padding (values unchanged, so float64 is exact)."""
    _, _, H, W = y.shape
    pr, pb = net.get_padding_size(H, W, 4)
    return F.pad(y.double(), (0, pr, 0, pb), mode='replicate').to(y.dtype)


def _z_int(fx, z):
    """Hyper latent symbols: round(z) from its int16 value z * 2^-fa (half up), clipped like upstream."""
    zi = torch.floor(z.double() / 2 ** fx.fa + 0.5)
    return torch.clamp(zi, -128., 127.)


def _on_grid(fx, v, what):
    """Round a float64 value to the activation grid and saturate it to int16; returns the float value."""
    return fx.to_float(fx.sat(torch.floor(v * 2 ** fx.fa + 0.5), what))


class FullIntIntra(LoopIntra):
    def __init__(self, net, tables, device, policy=None):
        super().__init__(net, tables, device, policy)
        assert self.fx.rt16, 'the full-model variant is the RT16 re-implementation (EXACTRT_RT16=1)'
        self.fx.prepare(net.enc, 'enc'); self.fx.prepare(net.hyper_enc, 'hyper_enc')
        self.q_scale_enc = self.fx.quantize_param(net.q_scale_enc)

    def _analysis(self, x, qp):
        fx, e = self.fx, self.net.enc
        xi = fx.sat(fx.from_float(x), 'input frame')
        out = fx.run(e.enc_1, F.pixel_unshuffle(xi, 8))
        out = fx.mul(out, self.q_scale_enc[qp:qp + 1])
        y = fx.run(e.enc_2, out)
        z = fx.run(self.net.hyper_enc, _pad_y(self.net, y))
        return fx.to_float(y), _z_int(fx, z)

    def _q(self, p):
        """Both quant steps from the sigmoid LUT (q_enc exact here too): 1.5 * sigmoid + 0.5 on the grid."""
        _, q_dec = super()._q(p)
        q_enc = torch.floor(1.5 * self.fx.sigmoid(p[:, :1]) + 0.5 * 2 ** self.fa + 0.5)
        return self.fx.to_float(q_enc), q_dec

    def _scale_y(self, y, q_enc):
        return _on_grid(self.fx, y.double() * q_enc, 'y * q_enc')


class FullIntInter(LoopInter):
    def __init__(self, net, tables, device, policy=None):
        super().__init__(net, tables, device, policy)
        assert self.fx.rt16, 'the full-model variant is the RT16 re-implementation (EXACTRT_RT16=1)'
        self.fx.prepare(net.encoder, 'encoder'); self.fx.prepare(net.hyper_encoder, 'hyper_encoder')
        self.q_encoder = self.fx.quantize_param(net.q_encoder)

    def _analysis(self, x, ctx, qp):
        fx, e = self.fx, self.net.encoder
        xi = fx.sat(fx.from_float(x), 'input frame')
        f = fx.conv(e.conv1, F.pixel_unshuffle(xi, 8))
        f = fx.run(e.conv2, torch.cat((f, self.ctx_int), dim=1))
        f = fx.run(e.conv3, f)
        f = fx.mul(f, self.q_encoder[qp:qp + 1])
        y = fx.conv(e.down, f)
        z = fx.run(self.net.hyper_encoder.conv, _pad_y(self.net, y))
        return fx.to_float(y), _z_int(fx, z)

    def _scale_y(self, y, q_dec):
        return _on_grid(self.fx, y.double() / q_dec, 'y / q_dec')

    def _synth(self, y_hat, q_dec, ctx, qp):
        """Exact reference feature (as LoopInter) and an exact display picture from it."""
        fx, net = self.fx, self.net
        d = net.decoder
        feat = fx.run(d.up, fx.mul_aa(y_hat, q_dec * 2 ** self.fa))
        feat = fx.run(d.conv1, torch.cat((feat, self.ctx_int), dim=1))
        feat = fx.mul(fx.conv(d.conv2, feat), self.q_decoder[qp:qp + 1])
        self.ref_feature, self.ref_frame = feat, None
        r = net.recon_generation_net
        out = fx.mul(fx.run(r.conv, feat), self.q_recon[qp:qp + 1])
        frame = fx.clamp01(F.pixel_shuffle(fx.conv(r.head, out), 8))
        return fx.to_dtype(frame, next(net.decoder.parameters()).dtype)
