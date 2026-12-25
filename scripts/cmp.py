# Compare encoder-side vs decoder-side index logs from xdev.py.
# usage: python cmp.py enc.npz dec.npz
import json, sys
import numpy as np
e, d = np.load(sys.argv[1], allow_pickle=True), np.load(sys.argv[2], allow_pickle=True)
dj = json.load(open(sys.argv[2].replace('.npz', '.json')))
calls_per_frame = {}
for f in e['frame']:
    calls_per_frame[f] = calls_per_frame.get(f, 0) + 1
first = None
n_diff_frames = []
for k in range(min(len(e['idx']), len(d['idx']))):
    f = int(e['frame'][k]); step = k - list(e['frame']).index(f)
    ie, id_ = e['idx'][k].astype(int), d['idx'][k].astype(int)
    se, sd = e['skip'][k], d['skip'][k]
    di = np.nonzero(ie != id_)[0]; ds = np.nonzero(se != sd)[0] if se is not None else []
    if len(di) or len(ds):
        n_diff_frames.append((f, step, len(di), len(ds)))
        if first is None:
            shp = e['shape'][k]
            pos = int(di[0]) if len(di) else int(ds[0])
            first = dict(frame=f, step=step, shape=shp, flat=pos, chw=np.unravel_index(pos, shp)[1:],
                         enc_idx=int(ie[pos]), dec_idx=int(id_[pos]), n_idx=len(di), n_skip=len(ds),
                         max_abs=int(np.abs(ie - id_).max()))
assert (e['frame'] == d['frame'][:len(e['frame'])]).all()
print('first difference:', first)
print('differing (frame, step, #idx, #skip) first 8:', n_diff_frames[:8], 'total calls with diffs:', len(n_diff_frames))
print('psnr first/min/last: %.2f %.2f %.2f' % (dj['psnr'][0], min(dj['psnr']), dj['psnr'][-1]))
