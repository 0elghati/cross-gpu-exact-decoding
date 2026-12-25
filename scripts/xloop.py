"""I + P sequence test of the exact feature loop (training-free, upstream DCVC-RT weights).

python scripts/xloop.py tables                                  # builds tables/loop_{image,video}.pt once
python scripts/xloop.py enc|dec --dev cuda|cpu --dtype fp16|fp32 --bin X.bin --log X.json \
    [--qp 0 21 42 63] [--frames 32]
Logs per frame: bits, PSNR, sha of yhat, of every index/skip map, and of the reference feature.
"""
import argparse, hashlib, io, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'DCVC-RT')]
import torch
from src.models.image_model import DMCI
from src.models.video_model import DMC
from src.utils.common import get_state_dict
from src.utils.stream_helper import write_sps, write_ip, read_header, read_sps_remaining, \
    read_ip_remaining, NalType, SPSHelper
from src.utils.video_reader import YUV420Reader
from src.utils.transforms import ycbcr420_to_444_np, yuv_444_to_420
from src.utils.metrics import calc_psnr
from src.layers.cuda_inference import replicate_pad
from exactrt import tables as T
from exactrt.intra import ExactIntra
from exactrt.loop import LoopIntra, LoopInter, EntropyOnlyInter
from exactrt.rt16 import FullIntIntra, FullIntInter

p = argparse.ArgumentParser()
p.add_argument('mode'); p.add_argument('--dev', default='cuda'); p.add_argument('--dtype', default='fp16')
p.add_argument('--bin'); p.add_argument('--log')
p.add_argument('--qp', type=int, nargs='+', default=[0, 21, 42, 63]); p.add_argument('--frames', type=int, default=32)
p.add_argument('--pckpt', default=None, help='calibrated / fine-tuned P-frame weights (state_dict of a .pt)')
p.add_argument('--fa', type=int, default=14); p.add_argument('--fw', type=int, default=18)
p.add_argument('--rt16', action='store_true', help='DCVC-RT int16 re-implementation tables (needs EXACTRT_RT16=1 at run time)')
p.add_argument('--design', default='loop', choices=['loop', 'entropy', 'full16'],
               help='loop: exact feature loop; entropy: ablation, exact entropy branch only')
a = p.parse_args()
CK = os.path.join(ROOT, 'DCVC-RT', 'checkpoints')
TAG = '_rt16' if a.rt16 else ''
TI, TV = (os.path.join(ROOT, 'tables', f'loop_{k}_fa{a.fa}_fw{a.fw}{TAG}.pt') for k in ('image', 'video'))
assert a.mode == 'tables' or a.rt16 == (os.environ.get('EXACTRT_RT16', '0') == '1'), 'use --rt16 with EXACTRT_RT16=1'


def nets():
    i = DMCI(); i.load_state_dict(get_state_dict(os.path.join(CK, 'cvpr2025_image.pth.tar')))
    v = DMC(); v.load_state_dict(get_state_dict(os.path.join(CK, 'cvpr2025_video.pth.tar')))
    if a.pckpt:  # encoder and decoder must load the same weights (they are part of the codec setting)
        v.load_state_dict(torch.load(a.pckpt, map_location='cpu', weights_only=False)['state_dict'])
    return i.eval(), v.eval()


if a.mode == 'tables':
    i, v = nets()
    for net, out in ((i, TI), (v, TV)):
        torch.save(T.build(net, a.fa, a.fw, 0.12, rt16=a.rt16), out)
        print(out, hashlib.sha256(open(out, 'rb').read()).hexdigest())
    sys.exit()

dev = 'cuda:0' if a.dev == 'cuda' else 'cpu'
dt = torch.float16 if a.dtype == 'fp16' else torch.float32
W, H = 1920, 1080
SRC = os.path.join(ROOT, 'data', 'BasketballDrive_1920x1080_50.yuv')
inet, pnet = nets()
inet, pnet = inet.to(dev), pnet.to(dev)
ti, tv = torch.load(TI, weights_only=False), torch.load(TV, weights_only=False)
T.install(inet, ti); T.install(pnet, tv)
if a.design == 'loop':
    ic, pc = LoopIntra(inet, ti, dev), LoopInter(pnet, tv, dev)  # quantize FP32 weights first
elif a.design == 'full16':  # RT16 full-model re-implementation (needs --rt16, EXACTRT_RT16=1)
    ic, pc = FullIntIntra(inet, ti, dev), FullIntInter(pnet, tv, dev)
else:
    ic, pc = ExactIntra(inet, ti, dev), EntropyOnlyInter(pnet, tv, dev)
inet, pnet = inet.to(dt), pnet.to(dt)
two = H * W > 1280 * 720
inet.set_use_two_entropy_coders(two); pnet.set_use_two_entropy_coders(two)
pr, pb = DMCI.get_padding_size(H, W, 16)
index_map = [0, 1, 0, 2, 0, 2, 0, 2]


def frames():
    rd = YUV420Reader(SRC, W, H)
    for _ in range(a.frames):
        y, uv = rd.read_one_frame()
        x = torch.from_numpy(ycbcr420_to_444_np(y, uv)).to(dev).float().div(255).unsqueeze(0).to(dt)
        yield replicate_pad(x, pb, pr), y[0], uv[0], uv[1]


def psnr(x_hat, y, u, v):
    yr, uvr = yuv_444_to_420(x_hat[:, :, :H, :W].float())
    yr = torch.clamp(yr * 255, 0, 255).round().squeeze(0).cpu().numpy()
    uvr = torch.clamp(uvr * 255, 0, 255).round().squeeze(0).cpu().numpy()
    return (6 * calc_psnr(y, yr[0]) + calc_psnr(u, uvr[0]) + calc_psnr(v, uvr[1])) / 8


sha = lambda t: hashlib.sha256((t.double() if t.dtype == torch.int64 else t).detach().cpu().numpy().tobytes()).hexdigest()[:16]  # int64 hashed as float64 so backends compare
res = {'mode': a.mode, 'dev': a.dev, 'dtype': a.dtype, 'design': a.design, 'fa': a.fa, 'fw': a.fw,
       'backend': ic.fx.backend, 'frames': []}


def after_intra(d):
    if a.design in ('loop', 'full16'):
        pc.set_ref_frame(ic.frame_int)
    else:  # upstream float DPB
        pnet.clear_dpb(); pnet.add_ref_frame(None, d['x_hat'])


def reset(last_qp):
    if a.design in ('loop', 'full16'):
        pc.reset_to_frame(last_qp)
    elif a.mode == 'enc':
        pnet.prepare_feature_adaptor_i(last_qp)
    else:
        pnet.reset_ref_feature()


def ref_state():
    if a.design in ('loop', 'full16'):
        return pc.ref_frame if pc.ref_feature is None else pc.ref_feature
    r = pnet.dpb[0]
    return r.frame if r.feature is None else r.feature

buf = io.BytesIO() if a.mode == 'enc' else io.BytesIO(open(a.bin, 'rb').read())
sh = SPSHelper()
with torch.no_grad():
    for qp in a.qp:
        last_qp = 0
        for f, (x, y, u, v) in enumerate(frames()):
            ic.log, pc.log = [], []
            t0 = time.time()
            if a.mode == 'enc':
                ada = 0
                if f == 0:
                    d = ic.compress(x, qp); cq = qp
                    after_intra(d)
                else:
                    if f % 64 == 1:
                        ada = 1; reset(last_qp)
                    cq = qp + [0, 8, 4][index_map[f % 8]]  # DMC.shift_qp
                    d = pc.compress(x, cq); last_qp = cq
                sps = {'sps_id': -1, 'height': H, 'width': W, 'ec_part': int(two), 'use_ada_i': ada}
                sid, new = sh.get_sps_id(sps); sps['sps_id'] = sid
                if new:
                    write_sps(buf, sps)
                write_ip(buf, f == 0, sid, cq, d['bit_stream'])
                bits = len(d['bit_stream']) * 8
            else:
                hd = read_header(buf)
                while hd['nal_type'] == NalType.NAL_SPS:
                    sh.add_sps_by_id(read_sps_remaining(buf, hd['sps_id'])); hd = read_header(buf)
                sps = sh.get_sps_by_id(hd['sps_id']); cq, bs = read_ip_remaining(buf)
                if hd['nal_type'] == NalType.NAL_I:
                    d = ic.decompress(bs, sps, cq)
                    after_intra(d)
                else:
                    if sps['use_ada_i']:
                        reset(last_qp)
                    d = pc.decompress(bs, sps, cq); last_qp = cq
                bits = len(bs) * 8
            if a.dev == 'cuda':
                torch.cuda.synchronize()
            ref = ref_state()
            rec = {'qp': qp, 'f': f, 'bits': bits, 's': time.time() - t0, 'y_hat': sha(d['y_hat']),
                   'idx': [sha(ix) + sha(kp) for ix, kp in (ic.log or pc.log)], 'feat': sha(ref),
                   'psnr': psnr(d['x_hat'], y, u, v)}
            res['frames'].append(rec)
            print({k: rec[k] for k in ('qp', 'f', 'bits', 's', 'psnr')}, flush=True)
if a.mode == 'enc':
    open(a.bin, 'wb').write(buf.getvalue())
res['fx_max_bound_log2'] = max(float(torch.tensor(c.fx.max_bound).log2()) for c in (ic, pc))
json.dump(res, open(a.log, 'w'), indent=1)
print('fx max bound 2^%.1f' % res['fx_max_bound_log2'])
