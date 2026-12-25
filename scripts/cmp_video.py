"""Summarize an xvideo.py evaluation: RD vs upstream DCVC-RT and cross-device agreement.
usage: python scripts/cmp_video.py runs/xv/t1 [runs/upstream_out.json]"""
import json, os, sys
from collections import defaultdict
import numpy as np

d = sys.argv[1]
up_path = sys.argv[2] if len(sys.argv) > 2 else 'runs/upstream_out.json'
PIX = 1920 * 1080


def bd_rate(r1, p1, r2, p2):
    """Bjontegaard delta rate (%) of curve 2 vs curve 1, cubic fit of log-rate over PSNR."""
    l1, l2 = np.log(r1), np.log(r2)
    f1, f2 = np.polyfit(p1, l1, 3), np.polyfit(p2, l2, 3)
    lo, hi = max(min(p1), min(p2)), min(max(p1), max(p2))
    i1, i2 = np.polyint(f1), np.polyint(f2)
    a1 = np.polyval(i1, hi) - np.polyval(i1, lo)
    a2 = np.polyval(i2, hi) - np.polyval(i2, lo)
    return (np.exp((a2 - a1) / (hi - lo)) - 1) * 100, (lo, hi)


E = json.load(open(os.path.join(d, 'enc_g16.json')))['frames']
agg = defaultdict(lambda: [0, 0.0, 0])
for f in E:
    a = agg[f['qp']]; a[0] += f['bits']; a[1] += f['psnr']; a[2] += 1
qps = sorted(agg)
ex = {q: (agg[q][0] / agg[q][2] / PIX, agg[q][1] / agg[q][2]) for q in qps}
up = json.load(open(up_path))['HEVC_B']['BasketballDrive_1920x1080_50.yuv']
upq = {v['qp_i']: (v['ave_all_frame_bpp'], v['ave_all_frame_psnr']) for v in up.values()}
print('| qp | upstream bpp | upstream PSNR | exact bpp | exact PSNR (enc side) |')
print('|---|---|---|---|---|')
for q in qps:
    print(f'| {q} | {upq[q][0]:.4f} | {upq[q][1]:.3f} | {ex[q][0]:.4f} | {ex[q][1]:.3f} |')
r1, p1 = zip(*[upq[q] for q in qps]); r2, p2 = zip(*[ex[q] for q in qps])
bd, rng = bd_rate(np.array(r1), np.array(p1), np.array(r2), np.array(p2))
print(f'\nBD-rate exact vs upstream: {bd:+.2f}% (PSNR overlap {rng[0]:.2f}-{rng[1]:.2f} dB, 4 points, cubic)')

print('\n| encode | decode | ŷ identical | indexes+skip identical | ref feature identical | max |ΔPSNR| dB | dec s/frame |')
print('|---|---|---|---|---|---|---|')
for x in ('g16', 'g32', 'c32'):
    f = os.path.join(d, f'dec_g16_{x}.json')
    if not os.path.exists(f):
        continue
    D = json.load(open(f))['frames']
    n = len(D)
    yh = sum(a['y_hat'] == b['y_hat'] for a, b in zip(E, D))
    ix = sum(a['idx'] == b['idx'] for a, b in zip(E, D))
    ft = f"{sum(a['feat'] == b['feat'] for a, b in zip(E, D))}/{n}" if 'feat' in E[0] else 'n/a'
    dp = max(abs(a['psnr'] - b['psnr']) for a, b in zip(E, D))
    bad = [(b['qp'], b['f']) for a, b in zip(E, D) if a['y_hat'] != b['y_hat']][:3]
    print(f'| g16 | {x} | {yh}/{n} | {ix}/{n} | {ft} | {dp:.4f} | {np.mean([b["s"] for b in D]):.2f} |'
          + (f' first mismatches {bad}' if bad else ''))
