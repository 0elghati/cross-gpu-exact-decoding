# Cross-device encode/decode driver for upstream DCVC-RT. Mirrors test_video.py's loops,
# split into separate encode and decode runs, and logs every Gaussian table index.
# usage: python xdev.py {enc|dec} --dev cuda|cpu --dtype fp16|fp32 --bin X.bin --log X.npz [--qp 32]
# --src/--w/--h/--code set the clip and the DCVC-RT folder, --plain runs plain FP32
# (upstream's own PyTorch fallback instead of the custom CUDA kernels, TF32 off: plain FP32 on any GPU).
import argparse, contextlib, hashlib, io, json, sys, os
import numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument('mode'); p.add_argument('--dev', default='cuda'); p.add_argument('--dtype', default='fp16')
p.add_argument('--bin'); p.add_argument('--log'); p.add_argument('--qp', type=int, default=32)
p.add_argument('--frames', type=int, default=32); p.add_argument('--thres', type=float, default=0.12)
p.add_argument('--src', default='data/BasketballDrive_1920x1080_50.yuv')
p.add_argument('--w', type=int, default=1920); p.add_argument('--h', type=int, default=1080)
p.add_argument('--code', default='DCVC-RT'); p.add_argument('--plain', action='store_true')
a = p.parse_args()
sys.path.insert(0, a.code)
if a.plain:
    sys.modules['inference_extensions_cuda'] = None  # import fails, so upstream falls back to plain PyTorch
    os.environ['SUPPRESS_CUSTOM_KERNEL_WARNING'] = '1'
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # FP32, not TF32
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
if a.dev == 'cpu':  # upstream calls torch.cuda.* unconditionally; make them no-ops for CPU runs
    class _E:
        def record(self, *x): pass
        def wait(self, *x): pass
    torch.cuda.Event = _E
    torch.cuda.synchronize = lambda *x, **k: None
    torch.cuda.stream = lambda s: contextlib.nullcontext()
    torch.cuda.Stream = lambda *x, **k: None
from src.models.video_model import DMC
from src.models.image_model import DMCI
from src.models import entropy_models as em
from src.layers import cuda_inference as ci
from src.utils.common import get_state_dict
from src.utils.stream_helper import SPSHelper, NalType, write_sps, read_header, read_sps_remaining, read_ip_remaining, write_ip
from src.utils.video_reader import YUV420Reader
from src.utils.transforms import ycbcr420_to_444_np, yuv_444_to_420
from src.utils.metrics import calc_psnr
print('custom cuda kernels:', ci.CUSTOMIZED_CUDA_INFERENCE, 'torch', torch.__version__, flush=True)
dt = torch.float16 if a.dtype == 'fp16' else torch.float32
LOG = {'idx': [], 'skip': [], 'shape': [], 'frame': [], 'coded': []}
FR = [0]


def full_map(g, scales):
    s = scales.reshape(-1).clone()
    i, sk = ci.build_index_dec(s, g.scale_min, g.scale_max, g.log_scale_min, g.log_step_recip, g.force_zero_thres)
    return i.cpu().numpy().astype(np.uint8), (sk.cpu().numpy() if sk is not None else None)


def record(g, scales):
    i, sk = full_map(g, scales)
    LOG['idx'].append(i); LOG['skip'].append(sk)
    LOG['shape'].append(tuple(scales.shape)); LOG['frame'].append(FR[0])


oe, od = em.GaussianEncoder.build_indexes_encoder, em.GaussianEncoder.build_indexes_decoder


def he(g, symbols, scales):
    record(g, scales)
    out = oe(g, symbols, scales)
    LOG['coded'].append((out.cpu().numpy().astype(np.int32) & 0xFF).astype(np.uint8))
    return out


def hd(g, scales):
    record(g, scales)
    r = od(g, scales)
    LOG['coded'].append(r[0].cpu().numpy().astype(np.uint8))
    return r


em.GaussianEncoder.build_indexes_encoder = he
em.GaussianEncoder.build_indexes_decoder = hd
dev = 'cuda:0' if a.dev == 'cuda' else 'cpu'
root = a.code + '/checkpoints/'
inet = DMCI(); inet.load_state_dict(get_state_dict(root + 'cvpr2025_image.pth.tar')); inet = inet.to(dev).eval(); inet.update(a.thres)
pnet = DMC(); pnet.load_state_dict(get_state_dict(root + 'cvpr2025_video.pth.tar')); pnet = pnet.to(dev).eval(); pnet.update(a.thres)
inet.to(dt); pnet.to(dt)
W, H, src = a.w, a.h, a.src
pr, pb = DMCI.get_padding_size(H, W, 16)
two = H * W > 1280 * 720
inet.set_use_two_entropy_coders(two); pnet.set_use_two_entropy_coders(two)


def frame(rd):
    y, uv = rd.read_one_frame()
    x = torch.from_numpy(ycbcr420_to_444_np(y, uv)).to(dev).float().div(255).unsqueeze(0).to(dt)
    return x, y[0], uv[0], uv[1]


index_map = [0, 1, 0, 2, 0, 2, 0, 2]; reset_interval = 64
rd = YUV420Reader(src, W, H); res = {'psnr': [], 'md5': [], 'bits': [], 'env': dict(torch=torch.__version__, cuda=torch.version.cuda,
      cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0) if a.dev == 'cuda' else 'cpu',
      custom_kernels=ci.CUSTOMIZED_CUDA_INFERENCE, tf32=torch.backends.cudnn.allow_tf32, dtype=a.dtype, src=src, qp=a.qp)}
with torch.no_grad():
    if a.mode == 'enc':
        buf = io.BytesIO(); sh = SPSHelper(); pnet.set_curr_poc(0); last_qp = 0
        for f in range(a.frames):
            FR[0] = f
            x, *_ = frame(rd)
            xp = ci.replicate_pad(x, pb, pr)
            if f == 0:
                sps = {'sps_id': -1, 'height': H, 'width': W, 'ec_part': int(two), 'use_ada_i': 0}
                e = inet.compress(xp, a.qp); pnet.clear_dpb(); pnet.add_ref_frame(None, e['x_hat']); q = a.qp; isi = True
            else:
                fa = index_map[f % 8]; ada = int(reset_interval > 0 and f % reset_interval == 1)
                if ada:
                    pnet.prepare_feature_adaptor_i(last_qp)
                q = pnet.shift_qp(a.qp, fa)
                sps = {'sps_id': -1, 'height': H, 'width': W, 'ec_part': int(two), 'use_ada_i': ada}
                e = pnet.compress(xp, q); last_qp = q; isi = False
            sid, new = sh.get_sps_id(sps); sps['sps_id'] = sid
            if new:
                write_sps(buf, sps)
            res['bits'].append(write_ip(buf, isi, sid, q, e['bit_stream']) * 8)
        open(a.bin, 'wb').write(buf.getvalue())
    else:
        buf = io.BytesIO(open(a.bin, 'rb').read()); sh = SPSHelper(); pnet.set_curr_poc(0)
        for f in range(a.frames):
            FR[0] = f
            _, y, u, v = frame(rd)
            h = read_header(buf)
            while h['nal_type'] == NalType.NAL_SPS:
                sh.add_sps_by_id(read_sps_remaining(buf, h['sps_id'])); h = read_header(buf)
            sps = sh.get_sps_by_id(h['sps_id']); qp, bs = read_ip_remaining(buf)
            if h['nal_type'] == NalType.NAL_I:
                d = inet.decompress(bs, sps, qp); pnet.clear_dpb(); pnet.add_ref_frame(None, d['x_hat'])
            else:
                if sps['use_ada_i']:
                    pnet.reset_ref_feature()
                d = pnet.decompress(bs, sps, qp)
            xh = d['x_hat'][:, :, :H, :W].float()
            yr, uvr = yuv_444_to_420(xh)
            yr = torch.clamp(yr * 255, 0, 255).round().to(torch.uint8).squeeze(0).cpu().numpy()
            uvr = torch.clamp(uvr * 255, 0, 255).round().to(torch.uint8).squeeze(0).cpu().numpy()
            ps = (6 * calc_psnr(y, yr[0]) + calc_psnr(u, uvr[0]) + calc_psnr(v, uvr[1])) / 8
            res['psnr'].append(float(ps)); res['md5'].append(hashlib.md5(yr.tobytes() + uvr.tobytes()).hexdigest())
            print(f'frame {f} psnr {ps:.3f}', flush=True)
obj = lambda k: np.array(LOG[k] + [None], dtype=object)[:-1]  # keep ragged arrays as object
np.savez_compressed(a.log, idx=obj('idx'), skip=obj('skip'), coded=obj('coded'), shape=obj('shape'), frame=np.array(LOG['frame']))
json.dump(res, open(a.log.replace('.npz', '.json'), 'w'))
print('done', a.mode, a.dev, a.dtype, os.path.getsize(a.bin))
