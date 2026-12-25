"""Exact fixed-point evaluation of DCVC-RT / DCVC-UF decoder-side layers.

Activations are integers in units of 2**-fa, weights integers in units of 2**-fw. Every product and
partial sum stays below 2**52 (checked at run time), so the result is the same integer on any
device, in any summation order. Non-linearities come from lookup tables shipped as codec data.

Two backends compute the same integers:
  'f64'  integer-valued float64 tensors; GEMMs as float64 matmul (exact, any device).
  'int'  int64 tensors; on CUDA the GEMMs run on int8 tensor cores (torch._int_mm, exact int32
         accumulation) after splitting both operands into balanced base-256 digits; on CPU the GEMMs
         use float64 matmul (exact and faster there). Rounding uses arithmetic shifts.
Both must give byte-identical bitstreams; scripts compare them.
"""
import os

import torch
import torch.nn.functional as F
from torch import nn

from src.layers.layers import DepthConvBlock, ResidualBlockUpsample, ResidualBlockWithStride2, \
    SubpelConv2x, WSiLU, WSiLUChunkAdd

EXACT_LIMIT = 2.0 ** 53
INT32_LIMIT = 2 ** 31
INT16_MAX = 2 ** 15 - 1
CAP2 = (256 ** 2 - 1) * 127 // 255  # largest |x| two balanced int8 digits represent (32639)
INT16_ABS = 2 ** 15  # max|x| of an int16 value (-32768); checks on max|.| cannot tell +32768 from -32768


def build_sigmoid_lut(fa, lut_range=16):
    """sigmoid(x) on [-lut_range, lut_range) * 2**fa; outside it rounds to 0 or 1 at fa <= 20."""
    n = lut_range << fa
    x = torch.arange(-n, n, dtype=torch.float64) / 2 ** fa
    return torch.floor(torch.sigmoid(x) * 2 ** fa + 0.5)


def build_wsilu_lut(fa, lut_range):
    """WSiLU(x) = x * sigmoid(4x) on the grid [-lut_range, lut_range) * 2**fa.
    Outside the range the result rounds to x (x > 0) or 0 (x < 0) at any fa <= 20."""
    n = lut_range << fa
    x = torch.arange(-n, n, dtype=torch.float64) / 2 ** fa
    return torch.floor(x * torch.sigmoid(4 * x) * 2 ** fa + 0.5)


def build_rt16_wsilu_lut(fa, lut_range):
    """WSiLU as DCVC-RT's int16 mode computes it (arXiv 2502.20762, Sec. 4.5 / App. B.1, B.4): a sigmoid LUT on
    the int16 value of 4x, then the product x * sigmoid rescaled to the activation grid. Two roundings:
    s = round(2^fa * sigmoid(4x)), y = round(x * s / 2^fa) (round half up; the paper does not state the mode;
    4x saturates to int16 as the LUT input). Outside +-lut_range the result is x (x > 0) or 0 (x < 0), as for
    build_wsilu_lut. Being a function of the integer x only, it is shipped as one table."""
    n = lut_range << fa
    xi = torch.arange(-n, n, dtype=torch.float64)
    x4 = torch.clamp(4 * xi, -2 ** 15, 2 ** 15 - 1)
    s = torch.floor(torch.sigmoid(x4 / 2 ** fa) * 2 ** fa + 0.5)
    return torch.floor(xi * s / 2 ** fa + 0.5)


def coarse_wsilu(lut, c):
    """WSiLU with a coarse delta table (EXACTRT_WSILU_SHIFT=c): WSiLU(x) = max(x, 0) + dc[(x + h) >> c] on [-h, h]
    (0 outside), where [-h, h] is the range on which the shipped table differs from max(x, 0), and dc holds the shipped
    table's delta at the centre of each bin of 2^c grid steps. Returns the same rule as a full-resolution table (used
    by every non-Triton path, so all backends compute the same integers) and (dc int16, h, c) for exact_gemm2."""
    lut = lut.cpu().to(torch.int64)
    n = lut.numel() // 2
    x = torch.arange(-n, n)
    d = lut - x.clamp_min(0)
    nz = d.nonzero().flatten()
    h = int(max(-x[nz.min()].item(), x[nz.max()].item()))
    nb = (2 * h >> c) + 1
    centre = torch.clamp(-h + torch.arange(nb) * 2 ** c + (2 ** c >> 1), max=h)
    dc = d[centre + n]
    assert int(dc.abs().max()) < 2 ** 15
    inside = x.abs() <= h
    full = x.clamp_min(0) + torch.where(inside, dc[((x + h) >> c).clamp(0, nb - 1)], 0)
    return full, (dc.to(torch.int16), h, c)


def _digit_offset(n_limbs):
    """B = 128 * (256^L - 1) / 255: u = x + B has base-256 digits b_j and x = sum (b_j - 128) 256^j."""
    return 128 * (256 ** n_limbs - 1) // 255


def _n_limbs(xmax):
    n = 1
    while xmax > (256 ** n - 1) * 127 // 255:  # the tighter (positive) side of the offset range
        n += 1
    return n


# Fused integer kernels. Integer ops are exact, so fusing them cannot change a result (the
# byte-identical regression against the float64 backend checks this). Shift amounts and limb
# counts are baked in as constants (one small compiled kernel per value); shapes stay dynamic.
# EXACTRT_COMPILE=0 runs the same functions eagerly.
_COMPILE = os.environ.get('EXACTRT_COMPILE', '1') == '1'
if _COMPILE:
    import torch._inductor.config
    # torch 2.6: reloading a cached dynamic-shape graph fails ("unary ~: SymBool"); recompile per process
    torch._inductor.config.fx_graph_cache = False
_kernels = {}


def _kernel(name, const, make):
    key = (name, const)
    if key not in _kernels:
        f = make(const)
        _kernels[key] = torch.compile(f, dynamic=True) if _COMPILE else f
    return _kernels[key]


def _make_digits(n_limbs):
    off = _digit_offset(n_limbs)

    def f(x):  # int64 (r, c) -> (stacked int8 digits (n_limbs, r, c), max|x|); x = sum d_j 256^j
        u = x + off
        d = torch.stack([(((u >> (8 * j)) & 255) - 128).to(torch.int8) for j in range(n_limbs)])
        return d, x.abs().amax()
    return f


def _make_combine(k):
    half = 1 << (k - 1)

    def f(parts, shifts, bias):  # sum_t parts[t] 256^shifts[t] + bias, then floor(/2^k + 0.5)
        acc = bias.to(torch.int64)
        for s, c in zip(shifts, parts):
            acc = acc + (c.to(torch.int64) << (8 * s))
        return (acc + half) >> k
    return f


def _make_dw(k):
    half = 1 << (k - 1)

    def f(xp, w, b):  # depthwise 3x3 on a padded input, + bias, then floor(/2^k + 0.5); and max|x|
        H, W = xp.shape[2] - 2, xp.shape[3] - 2
        acc = b
        for i in range(3):
            for j in range(3):
                acc = acc + w[:, 0, i, j].view(1, -1, 1, 1) * xp[:, :, i:i + H, j:j + W]
        return (acc + half) >> k, xp.abs().amax()
    return f


def _make_dw_rows(_):
    def f(xp, w, b, s):  # int32 padded input, per-channel shift s; int64 inside, int32 out
        H, W = xp.shape[2] - 2, xp.shape[3] - 2
        acc = b
        for i in range(3):
            for j in range(3):
                acc = acc + w[:, 0, i, j].view(1, -1, 1, 1) * xp[:, :, i:i + H, j:j + W].to(torch.int64)
        r = (acc + (torch.ones_like(s) << (s - 1))) >> s
        return r.to(torch.int32), xp.abs().amax(), r.abs().amax()
    return f


def _make_wsilu(spec):
    n, mode = spec  # mode: 0 plain, 2 = DCVC-RT halves chunk-add, 4 = DCVC-UF interleaved chunk-add

    def f(x, lut):
        idx = (x + n).clamp(0, 2 * n - 1).long()
        y = torch.where((x >= -n) & (x < n), lut[idx], x.clamp_min(0))
        if mode == 2:
            a, b = y.chunk(2, 1)
            return a + b
        if mode == 4:
            return y[:, 0::4] + y[:, 1::4] + y[:, 2::4] + y[:, 3::4]
        return y
    return f


def int8_digits(x, n_limbs, rows, cols):
    """int64 (r, c) -> (n_limbs int8 (rows, cols) digit matrices, zero-padded; max|x| on device)."""
    if rows != x.shape[0] or cols != x.shape[1]:  # padding value 0 has all digits 0
        x = F.pad(x, (0, cols - x.shape[1], 0, rows - x.shape[0]), value=0)
    d, amax = _kernel('digits', n_limbs, _make_digits)(x.contiguous())
    return [d[j] for j in range(n_limbs)], amax


def _up(n, k):
    return (n + k - 1) // k * k


class FX:
    def __init__(self, lut, fa=14, fw=18, lut_range=8, sig_lut=None, backend=None):
        backend = backend or os.environ.get('EXACTRT_BACKEND', 'f64')
        assert backend in ('f64', 'int', 'triton')
        self.fa, self.fw, self.n, self.backend = fa, fw, lut_range << fa, backend
        # activations: float64 (reference), int64 ('int'), int32 ('triton'; range checked per frame)
        self.dt = {'f64': torch.float64, 'int': torch.int64, 'triton': torch.int32}[backend]
        # 0: one global weight scale 2^fw; n > 0: per-output-channel power-of-two scales so that each
        # weight fits n int8 digits (fewer tensor-core products per GEMM)
        self.wlimbs = int(os.environ.get('EXACTRT_WLIMBS', '0'))
        assert not (self.wlimbs and backend == 'int'), "per-channel weights need backend f64 or triton"
        self.wl = {}  # id(conv) -> weight digits for this layer (per-layer policy, see set_policy)
        # EXACTRT_WSILU_SHIFT=c: coarse WSiLU delta table, one entry per 2^c grid steps (part of the codec setting)
        self.wsh = int(os.environ.get('EXACTRT_WSILU_SHIFT', '0'))
        self._coarse = None
        if self.wsh:
            lut, self._coarse = coarse_wsilu(lut, self.wsh)
        self.lut = lut.to(self.dt)
        self.sig_lut = None if sig_lut is None else sig_lut.to(self.dt)
        self.cache = {}
        self.max_bound = 0.0  # largest worst-case |partial sum| seen, for the exactness check
        self.max_x = 0  # largest GEMM input seen (sizes the digit split)
        # GEMM inputs are split into a fixed number of base-256 digits (no host sync per layer);
        # the deferred check below proves every input fitted.
        self.limbs = int(os.environ.get('EXACTRT_LIMBS', '3'))
        self.limb_cap = (256 ** self.limbs - 1) * 127 // 255
        self._pending = []  # (max|.| on device, coefficient, offset, cap, label) per exactness check
        # 'triton' GEMM kernel: 2 = exactrt.tri.exact_gemm2 where its bounds allow (default), 1 = exact_gemm only
        self.gemm = int(os.environ.get('EXACTRT_GEMM', '2'))
        self._delta = None  # (int16 delta table, h, shift) for exact_gemm2's WSiLU epilogue
        # EXACTRT_RT16=1: re-implementation of DCVC-RT's int16 mode (arXiv 2502.20762 Sec. 4.5, App. B.4):
        # activations int16 at K1 = 2^9, weights and biases int16 at one global K2 = 2^13, bias added as
        # round(K2 b) * K1, output round((acc) / K2). Every activation must fit int16: instead of the paper's
        # clip(., -32768, 32767): every stored activation saturates to int16 (sat()); clipped elements are counted
        # per layer in self.rt16_clip. GEMM inputs must already be int16 (a path that forgot to saturate raises).
        # Saturation is implemented on the 'f64' and 'int' backends; 'triton' runs RT16 only in report mode.
        self.rt16 = os.environ.get('EXACTRT_RT16', '0') == '1'
        if self.rt16:
            assert (fa, fw, self.wlimbs) == (9, 13, 0), 'RT16 needs fa=9, fw=13 and global weights (EXACTRT_WLIMBS=0)'
        # EXACTRT_RT16_REPORT=1 (measurement / timing only, results invalid): no saturation; int16 violations are
        # recorded per layer in self.rt16_viol {label: max |value|} instead of raising
        self.rt16_report = self.rt16 and os.environ.get('EXACTRT_RT16_REPORT', '0') == '1'
        assert not (self.rt16 and backend == 'triton' and not self.rt16_report), \
            'RT16 saturation needs EXACTRT_BACKEND=f64 or int (triton only with EXACTRT_RT16_REPORT=1)'
        self.rt16_clip = {}  # label -> number of saturated elements (device tensors, summed lazily)
        self.rt16_viol = {}
        self.names = {}  # id(conv) -> module path, for messages
        # Per-layer GEMM input scales (EXACTRT_APOLICY, see set_apolicy): conv id -> k. The GEMM input is rounded
        # from 2^-fa to 2^-(fa-k) and saturated to two int8 digits (|x| <= CAP2); the output shift absorbs 2^k.
        self.ak, self.apolicy, self.aclip = {}, False, {}
        self.acount = os.environ.get('EXACTRT_ACOUNT', '1') == '1'  # count clipped GEMM inputs (diagnostic only)
        # EXACTRT_ARANGE=path (measurement): record max|GEMM input| per conv (named by set_names), written at exit
        self.arange = None
        if os.environ.get('EXACTRT_ARANGE'):
            import atexit
            self.arange = {}
            atexit.register(self._dump_arange, os.environ['EXACTRT_ARANGE'])
        self._cur = ''   # name of the conv being evaluated (labels the checks it defers)

    def _defer(self, amax, coeff, add=0.0, cap=None, what=None):
        """Record a bound check: amax * coeff + add < 2^52 (and amax <= cap); verified in flush_checks."""
        if self.rt16 and cap is not None:  # every capped quantity is an activation (GEMM input or stored output)
            cap, what = min(cap, INT16_ABS), f'RT16: activation outside int16 ({self._cur}: {what or "input"})'
        self._pending.append((amax, coeff, add, cap, what))

    def _int16(self, amax, what):
        """RT16 only: the activation whose max|.| is amax must fit int16."""
        if self.rt16:
            self._pending.append((amax, 1.0, 0.0, INT16_ABS, f'RT16: activation outside int16 ({self._cur}: {what})'))

    def sat(self, x, what):
        """RT16: saturate a stored activation to int16 (the paper's clip), counting clipped elements. Else x."""
        if not self.rt16 or self.rt16_report:
            if self.rt16_report:
                self._int16(x.abs().amax(), what)
            return x
        label = f'{self._cur}: {what}'
        n = ((x > INT16_MAX) | (x < -INT16_MAX - 1)).sum()
        self.rt16_clip[label] = self.rt16_clip.get(label, 0) + n
        return torch.clamp(x, -INT16_MAX - 1, INT16_MAX)

    def clip_counts(self):
        return {k: int(v) for k, v in self.rt16_clip.items() if int(v)}

    def flush_checks(self):
        """Verify all deferred bounds with one device sync; raises if any computation may be inexact.
        Codecs call this once per frame/unit, before a result is used."""
        if not self._pending:
            return
        groups = {}  # stack per dtype (a few kernels instead of one conversion per check), one transfer
        for i, p in enumerate(self._pending):
            groups.setdefault(p[0].dtype, []).append(i)
        order = [i for idx in groups.values() for i in idx]
        flat = torch.cat([torch.stack([self._pending[i][0].reshape(()) for i in idx]).double()
                          for idx in groups.values()]).cpu().tolist()
        vals = [0.0] * len(order)
        for i, v in zip(order, flat):
            vals[i] = v
        for v, (_, coeff, add, cap, what) in zip(vals, self._pending):
            bound = v * coeff + add
            self.max_bound = max(self.max_bound, bound)
            assert bound < EXACT_LIMIT / 2, f'fixed-point overflow risk: {bound:.3e}'
            if cap is not None:
                self.max_x = max(self.max_x, v)
                if self.rt16_report and v > cap and what and what.startswith('RT16'):
                    self.rt16_viol[what] = max(self.rt16_viol.get(what, 0.0), v)
                    continue
                assert v <= cap, (what or f'GEMM input {v:.3e} exceeds {self.limbs} digits; set EXACTRT_LIMBS') + f' [value {v:.0f}, cap {cap}]'
        self._pending = []

    def to(self, device):
        self.lut = self.lut.to(device)
        if self.sig_lut is not None:
            self.sig_lut = self.sig_lut.to(device)
        self.cache = {}
        return self

    @property
    def device(self):
        return self.lut.device

    def _x(self, x):
        """Inputs may arrive as integer-valued float64 or int64; both are exact representations."""
        return x if x.dtype == self.dt else x.to(self.dt)

    def from_float(self, x):
        return torch.floor(x.double() * 2 ** self.fa + 0.5).to(self.dt)

    def to_float(self, x):
        return x.double() / 2 ** self.fa

    def to_dtype(self, x, dtype):
        """to_float(x).to(dtype) with identical rounding; one fused kernel on the 'triton' backend."""
        if self.backend == 'triton' and x.is_cuda and x.dtype == torch.int32 and dtype in (torch.float16, torch.float32):
            from . import tri
            return tri.to_float(x, self.fa, dtype)
        return self.to_float(x).to(dtype)

    def _round_shift(self, acc, k):
        """floor(acc / 2^k + 0.5), exactly, for either backend; k is an int or a broadcastable tensor."""
        if acc.dtype == torch.int64:
            if isinstance(k, torch.Tensor):
                k = k.to(torch.int64)
                return (acc + (torch.ones_like(k) << (k - 1))) >> k
            return (acc + (1 << (k - 1))) >> k
        if isinstance(k, torch.Tensor):
            return torch.floor(torch.ldexp(acc, -k.to(torch.int32)) + 0.5)  # ldexp: exact power-of-two scale
        return torch.floor(acc * 2.0 ** -k + 0.5)

    # ----- parameters -----------------------------------------------------------------------
    def prepare(self, module, tag=None):
        """Quantize all convs now, from the FP32 checkpoint weights (call before .half())."""
        tag = tag or type(module).__name__
        for n, m in module.named_modules():
            if isinstance(m, nn.Conv2d):
                self.names.setdefault(id(m), f'{tag}.{n}')
                assert m.weight.dtype == torch.float32
                self._params(m)

    def set_policy(self, net, tag, policy=None):
        """Per-layer weight digits: policy maps module-name prefixes '<tag>.<module path>' to a digit count
        (per-channel scales). policy=None reads the JSON file named by EXACTRT_WPOLICY, if set. Call before
        prepare(); the encoder and the decoder must use the same policy (it is part of the codec setting)."""
        if policy is None:
            path = os.environ.get('EXACTRT_WPOLICY')
            if not path:
                return
            import json
            policy = json.load(open(path))
        assert self.backend != 'int' or not policy, 'per-layer weight digits need backend f64 or triton'
        keys = sorted(policy, key=len, reverse=True)  # longest prefix wins
        for name, m in net.named_modules():
            if isinstance(m, nn.Conv2d):
                full = f'{tag}.{name}'
                k = next((k for k in keys if full == k or full.startswith(k + '.')), None)
                if k is not None:
                    assert id(m) not in self.cache, 'set_policy must run before prepare()'
                    self.wl[id(m)] = int(policy[k])

    def set_names(self, net, tag):
        """Name every conv of net '<tag>.<module path>' (the names policies use). Call before prepare()."""
        for name, m in net.named_modules():
            if isinstance(m, nn.Conv2d):
                self.names[id(m)] = f'{tag}.{name}'

    def _record_range(self, x2):
        v = x2.abs().max().to(torch.int64)
        old = self.arange.get(self._cur)
        self.arange[self._cur] = v if old is None else torch.maximum(old, v)

    def _dump_arange(self, path):
        import json
        old = json.load(open(path)) if os.path.exists(path) else {}  # several processes may add to one file
        for k, v in self.arange.items():
            old[k] = max(old.get(k, 0), int(v))
        json.dump(old, open(path, 'w'), indent=1, sort_keys=True)

    def set_apolicy(self, net, tag, policy=None):
        """Per-layer GEMM input scales: policy maps '<tag>.<conv path>' to k >= 0 (bits of input precision dropped so
        the input fits two int8 digits). With a policy every GEMM input saturates to +-CAP2 (k = 0 for convs it does not
        name), so EXACTRT_LIMBS=2 holds for every layer. policy=None reads the JSON named by EXACTRT_APOLICY.
        Part of the codec setting: encoder and decoder must use the same policy. Call before prepare()."""
        if policy is None:
            path = os.environ.get('EXACTRT_APOLICY')
            if not path:
                return
            import json
            policy = json.load(open(path))
        assert not self.rt16, 'per-layer input scales and the RT16 re-implementation are separate settings'
        self.apolicy = True
        for name, m in net.named_modules():
            if isinstance(m, nn.Conv2d) and f'{tag}.{name}' in policy:
                assert id(m) not in self.cache, 'set_apolicy must run before prepare()'
                self.ak[id(m)] = int(policy[f'{tag}.{name}'])

    def _preshift(self, P, x2):
        """Hybrid input scale: round x2 by 2^k (half up) and saturate to two int8 digits, counting clipped values."""
        if not self.apolicy:
            return x2
        k = P['k']
        if k:
            if x2.dtype in (torch.int32, torch.int64):
                x2 = (x2 + (1 << (k - 1))) >> k
            else:
                x2 = torch.floor(x2 * 2.0 ** -k + 0.5)
        n = (x2.abs() > CAP2).sum()
        self.aclip[self._cur] = self.aclip.get(self._cur, 0) + n
        return torch.clamp(x2, -CAP2, CAP2)

    def aclip_counts(self):
        return {k: int(v) for k, v in self.aclip.items() if int(v)}

    def _row_shifts(self, w, n=None):
        """Per-output-channel weight exponent: the largest k with max|w_c| * 2^k <= digit capacity.
        Exact float ops only (frexp, power-of-two scaling) on CPU, so every device gets the same k."""
        import math
        cap = (256 ** (n or self.wlimbs) - 1) * 127 // 255
        out = []
        for m in w.abs().flatten(1).amax(1).cpu().tolist():
            if m == 0.0:
                out.append(self.fw)
                continue
            k = -math.frexp(m)[1] + int(math.log2(cap)) + 2  # start above, then step down exactly
            while math.ldexp(m, k) > cap:
                k -= 1
            out.append(min(k, 30))
        return torch.tensor(out, dtype=torch.int64)

    def _params(self, conv):
        key = id(conv)
        if key not in self.cache:
            wf = conv.weight.detach().double().cpu()
            O = wf.shape[0]
            n = self.wl.get(key, self.wlimbs)  # per-layer policy, else the global setting
            s = self._row_shifts(wf, n) if n else torch.full((O,), self.fw, dtype=torch.int64)
            view = (-1,) + (1,) * (wf.dim() - 1)
            w = torch.floor(torch.ldexp(wf, s.view(view).to(torch.int32)) + 0.5)
            k = self.ak.get(key, 0)  # hybrid input scale: input at 2^-(fa-k), so output shift and bias units are s - k
            assert k == 0 or (s > k).all(), 'input scale larger than the weight exponent'
            s = s - k
            if conv.bias is None:  # DCVC-UF has some bias-free convs
                b = torch.zeros(O, dtype=torch.float64)
            elif self.rt16:  # int16 bias at K2, scaled by K1 in the accumulator (App. B.4, Alg. 1 line 11)
                b = torch.floor(torch.ldexp(conv.bias.detach().double().cpu(), s.to(torch.int32)) + 0.5)
                assert b.abs().max() <= INT16_MAX and w.abs().max() <= INT16_MAX, 'RT16: weight or bias outside int16'
                b = b * 2 ** self.fa
            else:
                b = torch.floor(torch.ldexp(conv.bias.detach().double().cpu(), (s + self.fa).to(torch.int32)) + 0.5)
            wsum = w.abs().flatten(1).sum(1).max().item()
            wdt = torch.int64 if self.backend == 'triton' else self.dt
            self.cache[key] = {'w': w.to(self.device, wdt), 'b': b.to(self.device, torch.int64 if self.backend != 'f64' else torch.float64),
                               's': s.to(self.device), 'bound': (wsum, b.abs().max().item()), 'wl': n, 'k': k}
        return self.cache[key]

    def quantize_param(self, p):
        """Fixed-point copy of a non-conv parameter (e.g. a per-qp channel scale), from FP32."""
        assert p.dtype == torch.float32
        return torch.floor(p.detach().double() * 2 ** self.fw + 0.5).to(self.device, self.dt)

    # ----- exact GEMM ---------------------------------------------------------------------------
    def _linear(self, P, wmat, x2, H, W):
        """round((wmat (O, K) @ x2 (K, N) + b) / 2^fw), exact, shaped (1, O, H, W).
        Every partial sum is bounded by max|x| * max_o sum|w_o| + max|b| (checked, deferred)."""
        b = P['b']
        O, K = wmat.shape
        wsum, bmax = P['bound']
        if self.backend == 'triton' and x2.is_cuda:
            return self._tri(P, wmat, x2, H, W)
        if self.backend == 'f64' or x2.device.type != 'cuda':
            if self.arange is not None:
                self._record_range(x2)
            x2 = self._preshift(P, x2)
            self._defer(x2.abs().amax(), wsum, bmax)
            self._int16(x2.abs().amax(), 'GEMM input')
            acc = torch.matmul(wmat.double(), x2.double())
            if self.backend != 'f64':
                acc = acc.to(torch.int64)
            out = self.sat(self._round_shift(acc + b.view(-1, 1), P['s'].view(-1, 1)).view(1, O, H, W), 'conv output')
            if self.dt == torch.int32:
                self._defer(out.abs().amax(), 1.0, 0.0, cap=2 ** 30)
            return out.to(self.dt)
        N = x2.shape[1]
        Kp, Np, Op = _up(max(K, 16), 8), _up(N, 8), max(_up(O, 8), 24)
        if 'wd' not in P or P['wd'][0] != wmat.data_ptr():
            wdig, _ = int8_digits(wmat, _n_limbs(wmat.abs().max().item()), Op, Kp)  # once per layer
            P['wd'] = (wmat.data_ptr(), wdig, F.pad(b.view(-1, 1), (0, 0, 0, Op - O)))
        _, wd, bp = P['wd']
        xd, amax = int8_digits(x2, self.limbs, Kp, Np)
        self._defer(amax, wsum, bmax, cap=self.limb_cap)
        assert Kp * 128 * 128 * min(len(wd), len(xd)) < INT32_LIMIT, 'int32 partial-sum overflow risk'
        parts = [torch._int_mm(wi, xj) for wi in wd for xj in xd]
        shifts = tuple(i + j for i in range(len(wd)) for j in range(len(xd)))
        out = _kernel(('combine', shifts), self.fw, _make_combine)(parts, shifts, bp)
        return self.sat(out[:O, :N].reshape(1, O, H, W), 'conv output')

    def _tri(self, P, wmat, x2, H, W, lut=None, group=1, res=(), perm=False):
        """'triton' backend: one fused exact GEMM (see exactrt.tri), int32 in and out."""
        from . import tri
        if self.arange is not None:
            self._record_range(x2)
        key = ('tri', perm)
        if key not in P:
            w, b, s = wmat.to(torch.int64), P['b'], P['s']
            if perm:  # put the two halves summed by DCVC-RT's chunk-add on adjacent rows
                O = w.shape[0]
                idx = torch.stack((torch.arange(O // 2), torch.arange(O // 2, O)), 1).flatten().to(w.device)
                w, b, s = w[idx], b[idx], s[idx]
            n = P['wl'] or _n_limbs(w.abs().max().item())  # per-channel digits, or as many as the global scale needs
            u = w + _digit_offset(n)
            wd = torch.stack([(((u >> (8 * j)) & 255) - 128).to(torch.int8) for j in range(n)]).contiguous()
            rows = None
            if self.gemm == 2:
                clo, chi, s32, chi_max = tri.rows2(b, s)
                if tri.fits2(n, self.limbs, wd.shape[2], chi_max):
                    rows = (clo, chi, s32)
            P[key] = (wd, b.contiguous(), s.to(torch.int32).contiguous(), rows)
        wd, b, s, rows = P[key]
        O = wd.shape[1]
        res = tuple(r.reshape(O // group, -1).contiguous() for r in res)
        if rows is not None:
            if lut is not None and self._delta is None:
                if self._coarse is not None:
                    dc, h, c = self._coarse
                    self._delta = (dc.to(x2.device), h, c)
                else:
                    self._delta = tri.wsilu_delta(self.lut) + (0,)
            xs, xcap = (P['k'], CAP2) if self.apolicy else (0, 0)  # hybrid input scale, fused in the prologue
            out, amax = tri.exact_gemm2(wd, x2.contiguous(), rows, self.limbs,
                                        delta=self._delta if lut is not None else None, group=group, res=res,
                                        xs=xs, xcap=xcap, count=self.acount)
            if self.apolicy and self.acount:
                self.aclip[self._cur] = self.aclip.get(self._cur, 0) + amax[3]
            self._defer(amax[2], 1.0, 0.0, cap=tri.RCAP - 1,
                        what='GEMM pre-activation reached the int32 clamp of exact_gemm2 (|r| >= 2^29 - 1)')
        else:
            x2 = self._preshift(P, x2)  # unfused path (layers exact_gemm2's bounds reject)
            out, amax = tri.exact_gemm(wd, x2.contiguous(), b, s, self.limbs, lut=lut, group=group, res=res)
        self._defer(amax[0], *P['bound'], cap=self.limb_cap)
        self._defer(amax[1], 1.0, 0.0, cap=2 ** 30)  # stored as int32 with headroom for one more add
        return out.view(1, O // group, H, W)

    def _tri_conv(self, conv, x, **kw):
        self._cur = self.names.get(id(conv), '?')
        P = self._params(conv)
        _, C, H, W = x.shape
        return self._tri(P, P['w'].view(-1, C), x.reshape(C, H * W), H, W, **kw)

    def _dcb_fused(self, m, x):
        """DepthConvBlock as 4 fused exact GEMMs + 1 depthwise kernel ('triton' backend)."""
        if m.adaptor is not None:
            x = self.conv(m.adaptor, x)
        t = self._tri_conv(m.dc[0], x, lut=self.lut)             # 1x1 + WSiLU
        t = self.dwconv3x3(m.dc[2], t)                            # depthwise 3x3
        out = self._tri_conv(m.dc[3], t, res=(x,))                # 1x1 + residual
        uf = hasattr(m.ffn[1], 'wsilu')                           # DCVC-UF: interleaved 4-way chunk-add
        t = self._tri_conv(m.ffn[0], out, lut=self.lut, group=4 if uf else 2, perm=not uf)
        return self._tri_conv(m.ffn[2], t, res=(out, x) if m.shortcut else (out,))

    # ----- layers ---------------------------------------------------------------------------
    def conv1x1(self, conv, x):
        P = self._params(conv)
        _, C, H, W = x.shape
        return self._linear(P, P['w'].view(-1, C), x.reshape(C, H * W), H, W)

    def dwconv3x3(self, conv, x):
        self._cur = self.names.get(id(conv), '?')
        P = self._params(conv)
        xp = F.pad(x, (1, 1, 1, 1)) if not (self.backend == 'triton' and x.is_cuda) else None
        if self.backend == 'int':
            out, amax = _kernel('dw', self.fw, _make_dw)(xp, P['w'], P['b'].view(1, -1, 1, 1))
            self._defer(amax, *P['bound'])
            self._int16(amax, 'depthwise input')
            return self.sat(out, 'depthwise output')
        if self.backend == 'triton' and x.is_cuda:
            from . import tri  # one fused kernel: padding by masks, int64 accumulation, both maxima
            out, amax = tri.dw3x3(x, P['w'], P['b'], P['s'])
            self._defer(amax[0], *P['bound'])
            self._defer(amax[1], 1.0, 0.0, cap=2 ** 30)
            return out
        self._defer(x.abs().amax(), *P['bound'])
        self._int16(x.abs().amax(), 'depthwise input')
        _, C, H, W = x.shape
        acc = P['b'].view(1, -1, 1, 1).expand(1, C, H, W).clone().to(P['b'].dtype)
        for i in range(3):
            for j in range(3):
                acc = acc + P['w'][:, 0, i, j].view(1, -1, 1, 1).to(acc.dtype) * xp[:, :, i:i + H, j:j + W].to(acc.dtype)
        return self.sat(self._round_shift(acc, P['s'].view(1, -1, 1, 1)).to(self.dt), 'depthwise output')

    def conv_im2col(self, conv, x):
        """Dense 3x3 conv (stride 1, padding 1): 9 shifted copies, ordered (c, i, j) like w."""
        P = self._params(conv)
        _, C, H, W = x.shape
        xp = F.pad(x, (1, 1, 1, 1))
        cols = torch.stack([xp[0, :, i:i + H, j:j + W] for i in range(3) for j in range(3)], 1)
        return self._linear(P, P['w'].view(P['w'].shape[0], -1), cols.reshape(C * 9, H * W), H, W)

    def conv3x3s2(self, conv, x):
        """Dense 3x3 stride-2 conv, padding 1: 9 strided copies ordered (c, i, j) like w, then one exact GEMM."""
        P = self._params(conv)
        _, C, H, W = x.shape
        Ho, Wo = (H - 1) // 2 + 1, (W - 1) // 2 + 1
        xp = F.pad(x, (1, 1, 1, 1))
        cols = torch.stack([xp[0, :, i:i + 2 * Ho:2, j:j + 2 * Wo:2] for i in range(3) for j in range(3)], 1)
        return self._linear(P, P['w'].view(P['w'].shape[0], -1), cols.reshape(C * 9, Ho * Wo), Ho, Wo)

    def conv2x2s2(self, conv, x):
        """2x2 stride-2 conv = pixel_unshuffle(2) + 1x1; unshuffle channel order (c, i, j) matches w."""
        P = self._params(conv)
        x = F.pixel_unshuffle(x, 2)
        _, C, H, W = x.shape
        return self._linear(P, P['w'].view(-1, C), x.reshape(C, H * W), H, W)

    def conv(self, conv, x):
        x = self._x(x)
        self._cur = self.names.get(id(conv), '?')
        if conv.kernel_size == (2, 2) and conv.stride == (2, 2) and conv.padding == (0, 0):
            return self.conv2x2s2(conv, x)
        if conv.kernel_size == (3, 3) and conv.stride == (2, 2) and conv.padding == (1, 1) and conv.groups == 1:
            return self.conv3x3s2(conv, x)  # encoder-side only (RT16 full-model re-implementation)
        assert conv.stride == (1, 1)
        if conv.kernel_size == (1, 1):
            return self.conv1x1(conv, x)
        assert conv.kernel_size == (3, 3) and conv.padding == (1, 1)
        if conv.groups == conv.in_channels == conv.out_channels:
            return self.dwconv3x3(conv, x)
        assert conv.groups == 1
        return self.conv_im2col(conv, x)

    def mul(self, x, p_int):
        """x * p with p from quantize_param; exact elementwise product, then requant."""
        x = self._x(x)
        if (self.backend == 'triton' and x.is_cuda and x.dim() == 4 and x.shape[0] == 1
                and p_int.shape == (1, x.shape[1], 1, 1)):
            from . import tri  # one fused kernel; also checks the int32 result (the unfused path does not)
            out, amax = tri.mul_shift(x, p_int, self.fw)
            self._defer(amax[0].double() * p_int.abs().amax().double(), 1.0)
            self._defer(amax[1], 1.0, 0.0, cap=2 ** 30)
            return out
        self._defer(x.abs().amax().double() * p_int.abs().amax().double(), 1.0)
        if self.dt == torch.int32:  # products need int64
            out = self._round_shift(x.long() * p_int.long(), self.fw).to(torch.int32)
        else:
            out = self._round_shift(x * p_int, self.fw)
        return self.sat(out, 'scale product')

    def mul_aa(self, a, b):
        """Product of two fixed-point activations (both 2^-fa), requantized to 2^-fa."""
        a, b = self._x(a), self._x(b)
        self._defer(a.abs().amax().double() * b.abs().amax().double(), 1.0)
        if self.dt == torch.int32:
            out = self._round_shift(a.long() * b.long(), self.fa).to(torch.int32)
        else:
            out = self._round_shift(a * b, self.fa)
        return self.sat(out, 'activation product')

    def wsilu(self, x, mode=0):
        x = self._x(x)
        if self.backend in ('int', 'triton') and x.is_cuda:
            y = _kernel('wsilu', (self.n, mode), _make_wsilu)(x, self.lut)
            return self.sat(y, 'chunk-add sum') if mode else y
        y = self._wsilu_eager(x)
        if mode == 2:
            a, b = y.chunk(2, 1)
            return self.sat(a + b, 'chunk-add sum')
        if mode == 4:
            return self.sat(y[:, 0::4] + y[:, 1::4] + y[:, 2::4] + y[:, 3::4], 'chunk-add sum')
        return y

    def _wsilu_eager(self, x):
        idx = (x + self.n).clamp(0, 2 * self.n - 1).long()
        inside = (x >= -self.n) & (x < self.n)
        return torch.where(inside, self.lut[idx], torch.clamp_min(x, 0))

    def sigmoid(self, x):
        """sigmoid from the shipped LUT on [-sig_range, sig_range); saturates to 0 / 1 outside."""
        x = self._x(x)
        n = self.sig_lut.numel() // 2
        idx = (x + n).clamp(0, 2 * n - 1).long()
        inside = (x >= -n) & (x < n)
        return torch.where(inside, self.sig_lut[idx], (x >= n).to(self.dt) * 2 ** self.fa)

    def clamp01(self, x):
        return torch.clamp(self._x(x), 0, 2 ** self.fa)

    def run(self, m, x):
        x = self._x(x)
        if isinstance(m, nn.Sequential):
            for sub in m:
                x = self.run(sub, x)
            return x
        if isinstance(m, nn.Conv2d):
            return self.conv(m, x)
        if isinstance(m, WSiLU):
            return self.wsilu(x)
        if isinstance(m, WSiLUChunkAdd):
            # DCVC-UF: interleaved 4-way sum; DCVC-RT: sum of two halves
            return self.wsilu(x, mode=4 if hasattr(m, 'wsilu') else 2)
        if isinstance(m, nn.PixelShuffle):
            return F.pixel_shuffle(x, m.upscale_factor)
        if isinstance(m, SubpelConv2x):
            return self.run(m.conv, x)
        if isinstance(m, ResidualBlockUpsample):
            return self.run(m.conv, self.run(m.up, x))
        if isinstance(m, ResidualBlockWithStride2):
            if m.down.kernel_size == (1, 1):  # DCVC-UF: pixel_unshuffle(2) then 1x1
                return self.run(m.conv, self.conv(m.down, F.pixel_unshuffle(x, 2)))
            return self.run(m.conv, self.conv(m.down, x))
        if isinstance(m, DepthConvBlock):
            if self.backend == 'triton' and x.is_cuda:
                return self._dcb_fused(m, x)
            if m.adaptor is not None:
                x = self.conv(m.adaptor, x)
            out = self.sat(self.run(m.dc, x) + x, 'residual sum')
            out = self.sat(self.run(m.ffn, out) + out, 'residual sum')
            if m.shortcut:
                out = self.sat(out + x, 'shortcut sum')
            return out
        raise TypeError(f"no exact implementation for {type(m).__name__}")
