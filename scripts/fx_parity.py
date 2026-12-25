"""Parity of NVCR's nvcr.fx.v1 programs with the research exact codec, stage by stage.

Computes every DCVC-RT normative stage with exactrt (FX, the setting given by the EXACTRT_* environment) on
realistic inputs, runs the exported NVCR program on the same inputs (fx_run, NVCR's CPU reference executor) and
compares every int32 output. Stages are chained (I outputs feed P stages) as in the codec.

usage (research env with Triton):
  EXACTRT_BACKEND=triton EXACTRT_LIMBS=2 EXACTRT_WLIMBS=2 EXACTRT_APOLICY=tables/policies/rt_hybrid_k1.json \
  EXACTRT_WSILU_SHIFT=3 EXACTRT_ACOUNT=0 python scripts/fx_parity.py PROGRAM_DIR FX_RUN WORK_DIR
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'DCVC-RT')]
from exactrt.fx import FX  # noqa: E402
from src.models.image_model import DMCI  # noqa: E402
from src.models.video_model import DMC  # noqa: E402

programs, fx_run, work = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
H = W = 240  # not a multiple of 64: exercises the latent crop
QP = 37
dev = torch.device('cuda')
torch.manual_seed(1)


def load(name, cls):
    state = torch.load(ROOT / 'DCVC-RT/checkpoints' / name, map_location='cpu', weights_only=True)
    state = state.get('state_dict', state)
    net = cls()
    net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in state.items()})
    return net.eval().float()


def fx_for(net, tag, modules, tables):
    fx = FX(tables['lut'], tables['fa'], tables['fw'], tables['lut_range'], sig_lut=tables['sig_lut'])
    fx.set_names(net, tag)
    fx.set_apolicy(net, tag)
    for m in modules:
        fx.prepare(m)
    return fx.to(dev)


inet, pnet = load('cvpr2025_image.pth.tar', DMCI), load('cvpr2025_video.pth.tar', DMC)
ti = torch.load(ROOT / 'tables/loop_image_fa14_fw18.pt', weights_only=False)
tp = torch.load(ROOT / 'tables/loop_video_fa14_fw18.pt', weights_only=False)
fi = fx_for(inet, 'i', [inet.hyper_dec, inet.y_prior_fusion, inet.y_spatial_prior_reduction, inet.y_spatial_prior,
                        inet.y_spatial_prior_adaptor_1, inet.y_spatial_prior_adaptor_2, inet.y_spatial_prior_adaptor_3,
                        inet.dec], ti)
fp = fx_for(pnet, 'p', [pnet.feature_adaptor_i, pnet.feature_adaptor_p, pnet.feature_extractor,
                        pnet.temporal_prior_encoder, pnet.decoder, pnet.recon_generation_net, pnet.hyper_decoder,
                        pnet.y_prior_fusion, pnet.y_spatial_prior], tp)
inet, pnet = inet.to(dev), pnet.to(dev)
fa = fi.fa
yh, yw, zh, zw = H // 16, W // 16, -(-H // 64), -(-W // 64)


def ints(shape, std):
    return (torch.randn(shape, device=dev) * std).round().clamp(-128, 127).to(torch.int32) * 2 ** fa


def crop(x):
    return x[..., :yh, :yw].contiguous()


qp_t = torch.full((1, 1, 1, 1), QP, dtype=torch.int32, device=dev)
latent_ref = torch.zeros((1, 1, yh, yw), dtype=torch.int32, device=dev)
failures = 0


def check(stage, inputs, expected):
    global failures
    d_in, d_out = work / stage / 'in', work / stage / 'out'
    d_in.mkdir(parents=True, exist_ok=True)
    d_out.mkdir(parents=True, exist_ok=True)
    for name, t in inputs.items():
        t = t.to(torch.int32).cpu().contiguous()
        c, h, w = t.shape[1:] if t.dim() == 4 else (t.shape[1], 1, 1)
        with open(d_in / f'{name}.bin', 'wb') as f:
            f.write(np.array([c, h, w], dtype='<i4').tobytes() + t.numpy().astype('<i4').tobytes())
    run = subprocess.run([fx_run, str(programs), stage, str(d_in), str(d_out)], capture_output=True, text=True)
    if run.returncode:
        print(f'{stage}: fx_run failed: {run.stderr.strip()}')
        failures += 1
        return
    for name, t in expected.items():
        raw = np.fromfile(d_out / f'{name}.bin', dtype='<i4')
        got = torch.from_numpy(raw[3:].copy()).view(t.shape)
        ok = torch.equal(got, t.to(torch.int32).cpu())
        diff = '' if ok else f' ({int((got != t.cpu()).sum())} of {t.numel()} differ)'
        print(f'{stage}.{name}: {"identical" if ok else "DIFFERENT"}{diff}  max|v| {int(t.abs().max())}')
        failures += not ok


with torch.no_grad():
    # ---- I-frame ----
    z = ints((1, 128, zh, zw), 2.0)
    params = crop(fi.run(inet.y_prior_fusion, fi.run(inet.hyper_dec, z)))
    common = fi.conv(inet.y_spatial_prior_reduction, params)
    check('i_prior', {'z_fixed': z, 'latent_ref': latent_ref}, {'params': params, 'common': common})
    y_hat = ints((1, 256, yh, yw), 3.0)
    for k in (1, 2, 3):
        a = getattr(inet, f'y_spatial_prior_adaptor_{k}')
        out = fi.run(inet.y_spatial_prior, fi.run(a, torch.cat((y_hat, common), 1)))
        check(f'i_spatial_prior_{k}', {'y_hat': y_hat, 'common': common}, {'scales_means': out})
    q_dec = torch.floor(1.5 * fi.sigmoid(params[:, 1:2]) + 0.5 * 2 ** fa + 0.5)
    out = fi.run(inet.dec.dec_1, fi.mul_aa(y_hat, q_dec))
    out = fi.run(inet.dec.dec_2, fi.mul(out, fi.quantize_param(inet.q_scale_dec)[QP:QP + 1]))
    frame = fi.clamp01(F.pixel_shuffle(out, 8))
    fi.flush_checks()
    check('i_synthesis', {'y_hat': y_hat, 'params': params, 'qp': qp_t}, {'frame': frame})

    # ---- P-frame ----
    qf, qd, qr = (fp.quantize_param(p) for p in (pnet.q_feature, pnet.q_decoder, pnet.q_recon))

    def extract(f):
        x1 = fp.run(pnet.feature_extractor.conv1, f)
        return fp.mul(x1, qf[QP:QP + 1]), fp.run(pnet.feature_extractor.conv2, x1)

    ctx_t, ctx = extract(fp.run(pnet.feature_adaptor_i, F.pixel_unshuffle(frame, 8)))
    check('p_reference_frame', {'frame': frame, 'qp': qp_t}, {'temporal_context': ctx_t, 'context': ctx})
    z = ints((1, 128, zh, zw), 2.0)
    hier = crop(fp.run(pnet.hyper_decoder.conv, z))
    params = fp.run(pnet.y_prior_fusion.conv, torch.cat((hier, fp.run(pnet.temporal_prior_encoder, ctx_t)), 1))
    check('p_prior', {'z_fixed': z, 'temporal_context': ctx_t, 'latent_ref': latent_ref}, {'params': params})
    y_hat = ints((1, 128, yh, yw), 3.0)
    out = fp.run(pnet.y_spatial_prior.conv, torch.cat((y_hat, params), 1))
    check('p_spatial_prior', {'y_hat': y_hat, 'params': params}, {'scales_means': out})
    q = torch.clamp_min(params[:, :128], 2 ** (fa - 1))
    d = pnet.decoder
    feat = fp.run(d.up, fp.mul_aa(y_hat, q))
    feat = fp.run(d.conv1, torch.cat((feat, ctx), 1))
    feat = fp.mul(fp.conv(d.conv2, feat), qd[QP:QP + 1])
    check('p_synthesis', {'y_hat': y_hat, 'params': params, 'context': ctx, 'qp': qp_t}, {'feature': feat})
    ctx_t, ctx = extract(fp.conv(pnet.feature_adaptor_p, feat))
    check('p_reference_feature', {'feature': feat, 'qp': qp_t}, {'temporal_context': ctx_t, 'context': ctx})
    r = pnet.recon_generation_net
    out = fp.mul(fp.run(r.conv, feat), qr[QP:QP + 1])
    frame = fp.clamp01(F.pixel_shuffle(fp.conv(r.head, out), 8))
    fp.flush_checks()
    check('p_reset_frame', {'feature': feat, 'qp': qp_t}, {'frame': frame})

print('parity:', 'all stages identical' if failures == 0 else f'{failures} mismatches')
sys.exit(1 if failures else 0)
