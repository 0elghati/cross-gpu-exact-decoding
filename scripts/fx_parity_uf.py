"""Parity of NVCR's DCVC-UF nvcr.fx.v1 programs with the research exact DCVC-UF (exactrt.uf), stage by stage.

Like fx_parity.py for DCVC-RT: computes every normative DCVC-UF stage with the research FXOps on random integer
inputs (the setting given by the EXACTRT_* environment), runs the exported program on the same inputs with fx_run
(NVCR's CPU reference executor) and compares every int32 output. Stages are chained as in the codec: the I-frame's
picture seeds the chunk, the chunk's feature feeds the next chunk and the reset path.

Expected entropy indexes follow the research rule: searchsorted over the index edges where scale > skip threshold,
and the exporter's skipped marker (255) elsewhere; I-frame indexes and means are the active element of each group.

usage (UF research env):
  EXACTRT_BACKEND=triton EXACTRT_LIMBS=2 EXACTRT_WLIMBS=2 EXACTRT_APOLICY=POLICY.json EXACTRT_WSILU_SHIFT=3 \
  EXACTRT_ACOUNT=0 uf/env/bin/python scripts/fx_parity_uf.py PROGRAM_DIR FX_RUN WORK_DIR
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
UF = ROOT / 'uf/DCVC'
sys.path[:0] = [str(ROOT), str(UF)]
from exactrt.uf import FXOps, UFIntra, UFInter  # noqa: E402
from src.models.image_model import DMCI  # noqa: E402
from src.models.video_model_ht import DMC, ModelStructure  # noqa: E402

programs, fx_run, work = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
H = W = 240  # not a multiple of 64: exercises the latent crop
QP = 37
SKIPPED = 255
dev = torch.device('cuda')
torch.manual_seed(1)


def load(name, net):
    state = torch.load(UF / 'checkpoints_uf' / name, map_location='cpu', weights_only=True)
    state = state.get('state_dict', state)
    net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in state.items()})
    return net.eval().float()


inet = load('cvpr2026_image.pth.tar', DMCI())
pnet = load('cvpr2026_video_hts.pth.tar', DMC(ModelStructure.HTS))
t = torch.load(ROOT / 'tables/uf_hts_fa14_fw18.pt', weights_only=False)
entropy = json.loads((programs / 'fx_entropy.json').read_text())
t['thres_int'] = float(entropy['skip_threshold'])
assert [int(v) for v in t['index_edges'].tolist()] == entropy['index_edges']
o = FXOps(t, dev)
ic, pc = UFIntra(inet, o, None, (0, 0)), UFInter(pnet, o, None, (0, 0))  # sets the policy and quantizes weights
inet, pnet = inet.to(dev), pnet.to(dev)
fa = t['fa']
yh, yw, zh, zw = H // 16, W // 16, -(-H // 64), -(-W // 64)
masks = [m.to(torch.int64) for m in inet.get_mask_4x(1, 256, yh, yw, dev)]


def i32(x):
    return o.fx._x(x).to(torch.int32)


def ints(shape, std):
    return (torch.randn(shape, device=dev) * std).round().clamp(-128, 127).to(torch.int64)


def index(scales):
    s = i32(scales).to(torch.int64)
    idx = torch.searchsorted(o.edges, s.reshape(-1).double(), right=True).view_as(s)
    return torch.where(s > entropy['skip_threshold'], idx, torch.full_like(idx, SKIPPED))


def gather(k, x):
    """The active element of each group at step k: (1, 64, h, w)."""
    x = i32(x).to(torch.int64) * masks[k]
    return sum(x[:, g * 64:(g + 1) * 64] for g in range(4))


def scatter(k, v):
    """A reduced (1, 64) tensor back at step k's active elements of all 256 channels."""
    return torch.cat([v] * 4, 1) * masks[k]


rows, cols = torch.arange(yh, device=dev).view(-1, 1) % 2, torch.arange(yw, device=dev).view(1, -1) % 2
parity = torch.stack([(2 * rows + cols == i).to(torch.int64) for i in range(4)]).unsqueeze(0)
qp_t = torch.full((1, 1, 1, 1), QP, dtype=torch.int64, device=dev)
latent_ref = torch.zeros((1, 1, yh, yw), dtype=torch.int64, device=dev)
failures = 0


def check(stage, inputs, expected):
    global failures
    d_in, d_out = work / stage / 'in', work / stage / 'out'
    d_in.mkdir(parents=True, exist_ok=True)
    d_out.mkdir(parents=True, exist_ok=True)
    doc = json.loads((programs / f'{stage}.fxprog.json').read_text())
    if 'parity' in [doc['tensors'][i]['name'] for i in doc['inputs']]:
        inputs = {**inputs, 'parity': parity}
    for name, x in inputs.items():
        x = i32(x).cpu().contiguous()
        with open(d_in / f'{name}.bin', 'wb') as f:
            f.write(np.array(x.shape[1:], dtype='<i4').tobytes() + x.numpy().astype('<i4').tobytes())
    run = subprocess.run([fx_run, str(programs), stage, str(d_in), str(d_out)], capture_output=True, text=True)
    if run.returncode:
        print(f'{stage}: fx_run failed: {run.stderr.strip()}')
        failures += 1
        return
    for name, x in expected.items():
        x = i32(x).cpu()
        got = torch.from_numpy(np.fromfile(d_out / f'{name}.bin', dtype='<i4')[3:].copy()).view(x.shape)
        ok = torch.equal(got, x)
        diff = '' if ok else f' ({int((got != x).sum())} of {x.numel()} differ)'
        print(f'{stage}.{name}: {"identical" if ok else "DIFFERENT"}{diff}  max|v| {int(x.abs().max())}')
        failures += not ok


with torch.no_grad():
    n = inet
    # ---- I-frame ----
    z = ints((1, n.bit_estimator_z.channel, zh, zw), 2.0) * 2 ** fa
    p = ic._prior(z // 2 ** fa, yh, yw)
    common = o.conv(n.y_spatial_prior_reduction, p)
    scales, means = p.chunk(2, 1)
    check('i_prior', {'z_fixed': z, 'latent_ref': latent_ref},
          {'common': common, 'indexes': gather(0, index(scales)), 'means': gather(0, means)})
    y_hat = None
    for k in range(4):
        symbols = ints((1, 64, yh, yw), 3.0)
        part = scatter(k, symbols * 2 ** fa + gather(k, means))
        inputs = {'symbols': symbols, 'symbol_means': gather(k, means)}
        if y_hat is not None:
            inputs['y_hat'] = y_hat
        y_hat = part if y_hat is None else i32(y_hat).to(torch.int64) + part
        if k == 3:
            frame = ic._synth(y_hat, QP)
            o.flush()
            check('i_synthesis', {**inputs, 'qp': qp_t}, {'frame': frame})
            break
        scales, means_next = ic._scales_means(p, k + 1, y_hat, common)
        check(f'i_spatial_prior_{k + 1}', {**inputs, 'common': common},
              {'y_hat_next': y_hat, 'indexes': gather(k + 1, index(scales)), 'means': gather(k + 1, means_next)})
        means = means_next

    # ---- HT-S chunk ----
    n = pnet
    pc.set_ref_frame(frame)
    pc._adapt()
    check('p_reference_frame', {'frame': frame}, {'memory': pc.memory, 'context': pc.ctx})

    def chunk():
        z = ints((1, n.bit_estimator_z.channel, zh, zw), 2.0)
        params, q_dec, scales, means = pc._params(z.double(), QP, yh, yw)
        reduced = o.conv(n.y_spatial_prior_reduction, params)
        check('p_prior', {'z_fixed': z * 2 ** fa, 'memory': pc.memory, 'qp': qp_t, 'latent_ref': latent_ref},
              {'q_dec': q_dec, 'indexes': index(scales), 'means': means, 'reduced': reduced})
        symbols = ints((1, 256, yh, yw), 3.0)
        y_hat = None
        for k in range(4):
            part = (symbols * 2 ** fa + i32(means).to(torch.int64)) * masks[k]
            inputs = {'symbols': symbols, 'symbol_means': means}
            if y_hat is not None:
                inputs['y_hat'] = y_hat
            y_hat = part if y_hat is None else i32(y_hat).to(torch.int64) + part
            if k < 3:
                means = pc._means(k + 1, y_hat, reduced)
                check(f'p_spatial_prior_{k + 1}', {**inputs, 'reduced': reduced},
                      {'y_hat_next': y_hat, 'means': means})
        ctx = pc.ctx
        d = n.decoder
        feat = o.run(d.up, o.mula(y_hat, q_dec))
        feat = o.mulp(o.run(d.conv1, torch.cat((feat, ctx), 1)), o.param(n.q_decoder, QP))
        o.flush()
        check('p_synthesis', {**inputs, 'q_dec': q_dec, 'context': ctx, 'qp': qp_t}, {'feature': feat})
        return feat

    feat = chunk()
    memory = pc.memory
    pc.ref = feat
    pc._adapt()
    check('p_reference_memory', {'memory': memory, 'feature': feat}, {'memory_next': pc.memory, 'context': pc.ctx})
    feat = chunk()
    r = n.recon_head
    pc.ref, pc.memory = o.run(r.conv2[-1], o.run(r.conv1[-1], feat)), None
    pc._adapt()
    o.flush()
    check('p_reset_reference', {'feature': feat}, {'memory': pc.memory, 'context': pc.ctx})
    chunk()

print('parity:', 'all stages identical' if failures == 0 else f'{failures} mismatches')
sys.exit(1 if failures else 0)
