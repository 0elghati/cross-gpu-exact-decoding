"""Fused exact integer GEMMs for the FX 'triton' backend.

out[o, n] = epilogue( round((sum_k W[o, k] * X[k, n] + b[o]) / 2^shift[o]) )

W is pre-split into LW balanced int8 digits, X (int32) is split into LA digits inside the kernel, and
every digit pair is an int8 tensor-core product with exact int32 accumulation (one accumulator per
digit shift). The epilogue recombines in int64, adds the bias, rounds by an arithmetic shift, and
optionally applies the shipped WSiLU table, sums groups of G adjacent rows (the chunk-add) and adds
up to two residual tensors. Everything is integer arithmetic, so the result equals the float64 /
int64 backends bit for bit. max|X| and max|out| are reduced into device scalars for the deferred
exactness checks.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _digit(x, OFF: tl.constexpr, J: tl.constexpr):
    return ((((x + OFF) >> (8 * J)) & 255) - 128).to(tl.int8)


_CONFIGS = [triton.Config({'BM': bm, 'BN': bn, 'BK': bk}, num_warps=w, num_stages=s)
            for bm, bn, bk, w, s in ((64, 64, 32, 4, 3), (128, 64, 32, 4, 3), (64, 128, 32, 4, 3),
                                     (64, 64, 64, 4, 3), (128, 128, 32, 8, 3), (128, 64, 64, 8, 3),
                                     (64, 256, 32, 8, 3), (128, 128, 64, 8, 2))]


# Autotuned per layer shape and digit count. Re-running a config is harmless: the output is fully
# rewritten and the max-trackers are idempotent atomic maxima.
@triton.autotune(configs=_CONFIGS, key=['O', 'K', 'N', 'LW', 'LA', 'G', 'NRES', 'WSILU'])
@triton.jit
def _exact_gemm_kernel(w_ptr, x_ptr, b_ptr, s_ptr, lut_ptr, r1_ptr, r2_ptr, out_ptr, amax_ptr,
                       O, K, N, stride_wd, NLUT,
                       LW: tl.constexpr, LA: tl.constexpr, OFF: tl.constexpr,
                       WSILU: tl.constexpr, G: tl.constexpr, NRES: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < O
    n_mask = offs_n < N
    a0 = tl.zeros((BM, BN), dtype=tl.int32)
    a1 = tl.zeros((BM, BN), dtype=tl.int32)
    a2 = tl.zeros((BM, BN), dtype=tl.int32)
    a3 = tl.zeros((BM, BN), dtype=tl.int32)
    a4 = tl.zeros((BM, BN), dtype=tl.int32)
    xmax = tl.zeros((BN,), dtype=tl.int32)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        k_mask = kk < K
        x = tl.load(x_ptr + kk[:, None] * N + offs_n[None, :], mask=k_mask[:, None] & n_mask[None, :], other=0)
        xmax = tl.maximum(xmax, tl.max(tl.abs(x), axis=0))
        d0 = _digit(x, OFF, 0)
        if LA > 1:
            d1 = _digit(x, OFF, 1)
        if LA > 2:
            d2 = _digit(x, OFF, 2)
        for i in tl.static_range(LW):
            w = tl.load(w_ptr + i * stride_wd + offs_m[:, None] * K + kk[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0)
            for j in tl.static_range(LA):
                if j == 0:
                    d = d0
                elif j == 1:
                    d = d1
                else:
                    d = d2
                if i + j == 0:
                    a0 = tl.dot(w, d, a0, out_dtype=tl.int32)
                elif i + j == 1:
                    a1 = tl.dot(w, d, a1, out_dtype=tl.int32)
                elif i + j == 2:
                    a2 = tl.dot(w, d, a2, out_dtype=tl.int32)
                elif i + j == 3:
                    a3 = tl.dot(w, d, a3, out_dtype=tl.int32)
                else:
                    a4 = tl.dot(w, d, a4, out_dtype=tl.int32)
    if pid_m == 0:
        tl.atomic_max(amax_ptr, tl.max(xmax, axis=0))
    acc = a0.to(tl.int64)
    if LW + LA > 2:
        acc += a1.to(tl.int64) << 8
    if LW + LA > 3:
        acc += a2.to(tl.int64) << 16
    if LW + LA > 4:
        acc += a3.to(tl.int64) << 24
    if LW + LA > 5:
        acc += a4.to(tl.int64) << 32
    b = tl.load(b_ptr + offs_m, mask=m_mask, other=0)
    s = tl.load(s_ptr + offs_m, mask=m_mask, other=1).to(tl.int64)
    half = tl.full((BM,), 1, tl.int64) << (s - 1)
    r = (acc + b[:, None] + half[:, None]) >> s[:, None]
    if WSILU:
        inside = (r >= -NLUT) & (r < NLUT)
        idx = tl.minimum(tl.maximum(r + NLUT, 0), 2 * NLUT - 1)
        lv = tl.load(lut_ptr + idx, mask=inside, other=0).to(tl.int64)
        r = tl.where(inside, lv, tl.maximum(r, 0))
    if G > 1:
        r = tl.sum(tl.reshape(r, (BM // G, G, BN)), axis=1)
    offs_o = pid_m * (BM // G) + tl.arange(0, BM // G)
    o_mask = offs_o < O // G
    msk = o_mask[:, None] & n_mask[None, :]
    ptr = offs_o[:, None] * N + offs_n[None, :]
    if NRES > 0:
        r += tl.load(r1_ptr + ptr, mask=msk, other=0).to(tl.int64)
    if NRES > 1:
        r += tl.load(r2_ptr + ptr, mask=msk, other=0).to(tl.int64)
    rmax = tl.max(tl.max(tl.abs(tl.where(msk, r, 0)), axis=1), axis=0)
    tl.atomic_max(amax_ptr + 1, tl.minimum(rmax, 2147483647).to(tl.int32))  # saturate, never wrap
    tl.store(out_ptr + ptr, r.to(tl.int32), mask=msk)


def digit_offset(n):
    return 128 * (256 ** n - 1) // 255


def exact_gemm(wd, x, bias, shift, la, lut=None, group=1, res=()):
    """wd: int8 (LW, O, K) weight digits; x: int32 (K, N); bias: int64 (O,); shift: int32 (O,).
    Returns (int32 (O // group, N), int32 [max|x|, max|out|] on device)."""
    LW, O, K = wd.shape
    N = x.shape[1]
    assert LW + la <= 6 and la <= 3 and O % group == 0 and 64 % group == 0
    out = torch.empty((O // group, N), dtype=torch.int32, device=x.device)
    amax = torch.zeros(2, dtype=torch.int32, device=x.device)
    r1 = res[0] if len(res) > 0 else out
    r2 = res[1] if len(res) > 1 else out
    lut_t = lut if lut is not None else bias
    grid = lambda meta: (triton.cdiv(O, meta['BM']), triton.cdiv(N, meta['BN']))
    _exact_gemm_kernel[grid](wd, x, bias, shift, lut_t, r1, r2, out, amax,
                             O, K, N, wd.stride(0), (lut.numel() // 2) if lut is not None else 0,
                             LW=LW, LA=la, OFF=digit_offset(la), WSILU=lut is not None, G=group,
                             NRES=len(res))
    return out, amax


# ---------------------------------------------------------------------------------------------------------------
# exact_gemm2: same integers as exact_gemm, faster (2026-11-09). Differences:
#  - tiles that do not spill registers on sm_89 (64x128x32, 8 warps, ...), elementwise running max of |x|
#  - the epilogue never uses int64: floor((sum_s a_s 256^s + bias + 2^(shift-1)) / 2^shift) is formed exactly from
#    the int32 accumulators as H * 2^24 + Lp (Lp in [0, 2^24)), with the per-row constant split into c_lo / c_hi
#  - the rounded value r is clamped to +-RCAP and max|r| goes to amax[2]; the host requires amax[2] < RCAP, so a
#    clamp can never pass silently. Below RCAP the WSiLU table, the chunk-add of <= 4 rows and the maxima are exact
#    in int32; residual adds use int64
#  - WSiLU(r) = max(r, 0) + delta[r]: an int16 table on the shipped table's non-trivial range only
# Only for LW + LA <= 5 (two-digit weights or fewer); the bounds below are checked once per layer.
RCAP = 2 ** 29 - 1

_CONFIGS2 = [triton.Config({'BM': bm, 'BN': bn, 'BK': bk}, num_warps=w, num_stages=s)
         for bm, bn, bk, w, s in ((64, 128, 32, 8, 3), (64, 128, 32, 8, 4), (64, 128, 64, 8, 2), (64, 64, 32, 4, 3),
                                  (64, 64, 64, 4, 3), (32, 128, 64, 4, 3), (32, 64, 64, 4, 3),
                                  # 64x128 tiles with 4 warps: fastest on DCVC-UF's large shapes (scripts/tune_gemm2_uf.py)
                                  (64, 128, 32, 4, 3), (64, 128, 32, 4, 2), (128, 64, 32, 4, 3))]


@triton.autotune(configs=_CONFIGS2, key=['O', 'K', 'N', 'LW', 'LA', 'G', 'NRES', 'WSILU'])
@triton.jit
def _exact_gemm2_kernel(w_ptr, x_ptr, clo_ptr, chi_ptr, s_ptr, lut_ptr, r1_ptr, r2_ptr, out_ptr, amax_ptr,
               O, K, N, stride_wd, NLUT,
               LW: tl.constexpr, LA: tl.constexpr, OFF: tl.constexpr,
               WSILU: tl.constexpr, G: tl.constexpr, NRES: tl.constexpr, RC: tl.constexpr,
               XS: tl.constexpr, XCAP: tl.constexpr, CNT: tl.constexpr, WSH: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < O
    n_mask = offs_n < N
    a0 = tl.zeros((BM, BN), dtype=tl.int32)
    a1 = tl.zeros((BM, BN), dtype=tl.int32)
    a2 = tl.zeros((BM, BN), dtype=tl.int32)
    a3 = tl.zeros((BM, BN), dtype=tl.int32)
    a4 = tl.zeros((BM, BN), dtype=tl.int32)
    xm = tl.zeros((BK, BN), dtype=tl.int32)
    nclip = tl.zeros((BK, BN), dtype=tl.int32)
    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        k_mask = kk < K
        x = tl.load(x_ptr + kk[:, None] * N + offs_n[None, :], mask=k_mask[:, None] & n_mask[None, :], other=0)
        if XCAP > 0:
            # hybrid per-layer input scale: x' = clamp(floor((x + h) / 2^XS), -XCAP, XCAP), h = 2^XS >> 1.
            # The clamp is done on x with the equivalent bounds [lo, hi]; the rounding shift is folded into the digit
            # extraction (u = x + OFF 2^XS + h, digits of u >> XS), so only the two clamp operations are added.
            lo = -XCAP * (1 << XS) - ((1 << XS) >> 1)
            hi = XCAP * (1 << XS) + (1 << XS) - 1 - ((1 << XS) >> 1)
            if CNT:
                nclip += ((x < lo) | (x > hi)).to(tl.int32)
            x = tl.minimum(tl.maximum(x, lo), hi)
            u = x + (OFF * (1 << XS) + ((1 << XS) >> 1))
        else:
            xm = tl.maximum(xm, tl.abs(x))
            u = x + OFF
        d0 = (((u >> XS) & 255) - 128).to(tl.int8)
        if LA > 1:
            d1 = (((u >> (XS + 8)) & 255) - 128).to(tl.int8)
        if LA > 2:
            d2 = (((u >> (XS + 16)) & 255) - 128).to(tl.int8)
        for i in tl.static_range(LW):
            w = tl.load(w_ptr + i * stride_wd + offs_m[:, None] * K + kk[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0)
            for j in tl.static_range(LA):
                if j == 0:
                    d = d0
                elif j == 1:
                    d = d1
                else:
                    d = d2
                if i + j == 0:
                    a0 = tl.dot(w, d, a0, out_dtype=tl.int32)
                elif i + j == 1:
                    a1 = tl.dot(w, d, a1, out_dtype=tl.int32)
                elif i + j == 2:
                    a2 = tl.dot(w, d, a2, out_dtype=tl.int32)
                elif i + j == 3:
                    a3 = tl.dot(w, d, a3, out_dtype=tl.int32)
                else:
                    a4 = tl.dot(w, d, a4, out_dtype=tl.int32)
    if pid_m == 0:
        if XCAP > 0:  # the clamp bounds every input by XCAP; each input tile is counted once (pid_m == 0 programs)
            tl.atomic_max(amax_ptr, XCAP)
            if CNT:
                tl.atomic_add(amax_ptr + 3, tl.sum(tl.sum(nclip, axis=1), axis=0))
        else:
            tl.atomic_max(amax_ptr, tl.max(tl.max(xm, axis=1), axis=0))
    # exact floor((sum_k a_k 256^k + c) / 2^s) in int32 (LW + LA <= 5):
    #   T = H * 2^24 + Lp, Lp in [0, 2^24); |L| < 2^27 and |H| < 2^27 for K < 2^11 (asserted on the host)
    clo = tl.load(clo_ptr + offs_m, mask=m_mask, other=0)
    chi = tl.load(chi_ptr + offs_m, mask=m_mask, other=0)
    s = tl.load(s_ptr + offs_m, mask=m_mask, other=24)
    L = a0 + clo[:, None]
    H = chi[:, None] + tl.zeros((BM, BN), dtype=tl.int32)
    if LW + LA > 2:
        L += (a1 & 0xFFFF) << 8
        H += a1 >> 16
    if LW + LA > 3:
        L += (a2 & 0xFF) << 16
        H += a2 >> 8
    if LW + LA > 4:
        H += a3
    H += L >> 24
    Lp = L & 0xFFFFFF
    d = tl.maximum(24 - s, 0)
    e = tl.maximum(s - 24, 0)
    lim = (1 << (30 - d))  # |H << d| <= 2^30; a clamped H gives |r| >= 2^30 - 2^d > RC (flagged)
    Hc = tl.minimum(tl.maximum(H, -lim[:, None]), lim[:, None])
    r = ((Hc << d[:, None]) >> e[:, None]) + (Lp >> tl.minimum(s, 31)[:, None])
    r = tl.minimum(tl.maximum(r, -RC), RC)
    rcm = tl.max(tl.max(tl.abs(tl.where(m_mask[:, None] & n_mask[None, :], r, 0)), axis=1), axis=0)
    tl.atomic_max(amax_ptr + 2, rcm)
    if WSILU:
        # WSiLU(r) = max(r, 0) + delta[r] on the table's non-trivial range [-NLUT, NLUT], 0 outside
        inside = (r >= -NLUT) & (r <= NLUT)
        dl = tl.load(lut_ptr + ((r + NLUT) >> WSH), mask=inside, other=0)  # WSH > 0: coarse table
        r = tl.maximum(r, 0) + dl.to(tl.int32)
    if G > 1:
        r = tl.sum(tl.reshape(r, (BM // G, G, BN)), axis=1)
    offs_o = pid_m * (BM // G) + tl.arange(0, BM // G)
    o_mask = offs_o < O // G
    msk = o_mask[:, None] & n_mask[None, :]
    ptr = offs_o[:, None] * N + offs_n[None, :]
    if NRES > 0:
        q = r.to(tl.int64) + tl.load(r1_ptr + ptr, mask=msk, other=0)
        if NRES > 1:
            q += tl.load(r2_ptr + ptr, mask=msk, other=0)
        qmax = tl.max(tl.max(tl.abs(tl.where(msk, q, 0)), axis=1), axis=0)
        tl.atomic_max(amax_ptr + 1, tl.minimum(qmax, 2147483647).to(tl.int32))
        tl.store(out_ptr + ptr, q.to(tl.int32), mask=msk)
    else:
        rmax = tl.max(tl.max(tl.abs(tl.where(msk, r, 0)), axis=1), axis=0)
        tl.atomic_max(amax_ptr + 1, rmax)
        tl.store(out_ptr + ptr, r, mask=msk)


def rows2(bias, shift):
    """Per-row constants for exact_gemm2: c = bias + 2^(shift-1) split as c_lo = c mod 2^24, c_hi = c >> 24."""
    c = bias.long() + (torch.ones_like(bias, dtype=torch.int64) << (shift.long() - 1))
    chi = c >> 24
    chi_max = int(chi.abs().max())
    if int(shift.min()) < 1 or int(shift.max()) > 31 or chi_max >= 2 ** 26:
        chi_max = 2 ** 62  # fits2 then rejects the layer: it runs on exact_gemm
    return ((c & 0xFFFFFF).to(torch.int32).contiguous(), (chi.clamp(-2 ** 30, 2 ** 30)).to(torch.int32).contiguous(),
            shift.to(torch.int32).contiguous(), chi_max)


def fits2(lw, la, K, chi_max):
    """exact_gemm2's int32 bounds: digit products |d_w d_x| <= 2^14, at most min(lw, la) pairs per digit shift."""
    if lw + la > 5 or la > 3:
        return False
    acc = min(lw, la) * K * 2 ** 14
    return acc < 2 ** 31 - 3 * 2 ** 24 and acc * (1 + 2 ** -8 + 2 ** -16) + chi_max + 16 < 2 ** 30


def wsilu_delta(lut):
    """int16 table of lut(x) - max(x, 0) on [-h, h], the range where it is non-zero; returns (table, h)."""
    n = lut.numel() // 2
    x = torch.arange(-n, n, device=lut.device)
    d = lut.long() - x.clamp_min(0)
    nz = d.nonzero().flatten()
    h = int(max(-x[nz.min()].item(), x[nz.max()].item()))
    assert int(d.abs().max()) < 2 ** 15 and h < n and int(lut.abs().max()) < 2 ** 29
    return d[n - h:n + h + 1].to(torch.int16).contiguous(), h


def exact_gemm2(wd, x, rows, la, delta=None, group=1, res=(), xs=0, xcap=0, count=True):
    """wd: int8 (LW, O, K) digits; x: int32 (K, N); rows = rows2(bias, shift)[:3];
    delta = wsilu_delta(lut) + (0,), or (coarse table, h, shift) from fx.coarse_wsilu, or None.
    xs, xcap: optional input rounding x -> floor(x / 2^xs + 1/2) and saturation to +-xcap (hybrid input scales);
    count: also count the clipped inputs (amax[3]); off saves the comparison in the inner loop.
    Returns (int32 (O // group, N), int32 [max|x|, max|out|, max|r| clamped, number of inputs clipped] on device)."""
    LW, O, K = wd.shape
    N = x.shape[1]
    assert O % group == 0 and 32 % group == 0 and group <= 4
    clo, chi, s32 = rows
    out = torch.empty((O // group, N), dtype=torch.int32, device=x.device)
    amax = torch.zeros(4, dtype=torch.int32, device=x.device)
    r1 = res[0] if len(res) > 0 else out
    r2 = res[1] if len(res) > 1 else out
    dt, h, *rest = delta if delta is not None else (clo, 0)
    wsh = rest[0] if rest else 0
    grid = lambda meta: (triton.cdiv(O, meta['BM']), triton.cdiv(N, meta['BN']))
    _exact_gemm2_kernel[grid](wd, x, clo, chi, s32, dt, r1, r2, out, amax, O, K, N, wd.stride(0), h,
                              LW=LW, LA=la, OFF=digit_offset(la), WSILU=delta is not None, G=group,
                              NRES=len(res), RC=RCAP, XS=xs, XCAP=xcap, CNT=bool(count and xcap), WSH=wsh)
    return out, amax


# ---------------------------------------------------------------------------------------------------------------
# Depthwise 3x3 (stride 1, zero padding 1) in one kernel: replaces F.pad + the torch.compile int64 kernel and its two
# max reductions. Same integers: out = (b + sum_ij w_ij x_shifted + 2^(s-1)) >> s per channel, stored as int32
# (wrapping exactly like .to(torch.int32)); amax = [max|x|, min(max|out before the int32 store|, 2^31 - 1)].
@triton.jit
def _dw3x3_kernel(x_ptr, w_ptr, b_ptr, s_ptr, out_ptr, amax_ptr, H, W,
                  TH: tl.constexpr, BW: tl.constexpr):
    c = tl.program_id(0)
    hs = tl.program_id(1) * TH + tl.arange(0, TH)
    ws = tl.program_id(2) * BW + tl.arange(0, BW)
    base = x_ptr + c * H * W
    om = (hs[:, None] < H) & (ws[None, :] < W)
    v = tl.load(base + hs[:, None] * W + ws[None, :], mask=om, other=0)
    xmax = tl.max(tl.max(tl.abs(v), axis=1), axis=0)
    acc = tl.load(b_ptr + c) + tl.load(w_ptr + c * 9 + 4) * v.to(tl.int64)
    for t in tl.static_range(9):
        if t != 4:
            hh = hs[:, None] + (t // 3 - 1)
            ww = ws[None, :] + (t % 3 - 1)
            m = (hh >= 0) & (hh < H) & (ww >= 0) & (ww < W)
            v = tl.load(base + hh * W + ww, mask=m, other=0)
            acc += tl.load(w_ptr + c * 9 + t) * v.to(tl.int64)
    s = tl.load(s_ptr + c)
    r = (acc + (tl.full((), 1, tl.int64) << (s - 1))) >> s
    tl.store(out_ptr + c * H * W + hs[:, None] * W + ws[None, :], r.to(tl.int32), mask=om)
    rmax = tl.max(tl.max(tl.abs(tl.where(om, r, 0)), axis=1), axis=0)
    tl.atomic_max(amax_ptr, xmax)
    tl.atomic_max(amax_ptr + 1, tl.minimum(rmax, 2147483647).to(tl.int32))


def dw3x3(x, w, b, s):
    """x: int32 (1, C, H, W); w: int64 (C, 1, 3, 3); b, s: int64 (C,). Returns (int32 out, int32 [max|x|, max|out|])."""
    _, C, H, W = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    amax = torch.zeros(2, dtype=torch.int32, device=x.device)
    TH, BW = 4, 128
    _dw3x3_kernel[(C, triton.cdiv(H, TH), triton.cdiv(W, BW))](x, w.contiguous(), b.contiguous(), s.contiguous(),
                                                             out, amax, H, W, TH=TH, BW=BW, num_warps=4)
    return out, amax


# ---------------------------------------------------------------------------------------------------------------
# Per-channel fixed-point product (FX.mul on the 'triton' backend): out = (x * p_c + 2^(k-1)) >> k in int64, stored
# as int32 (wrapping like .to(torch.int32)); amax = [max|x|, min(max|out before store|, 2^31 - 1)].
@triton.jit
def _mul_shift_kernel(x_ptr, p_ptr, out_ptr, amax_ptr, HW, K: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW
    x = tl.load(x_ptr + c * HW + offs, mask=m, other=0)
    r = (x.to(tl.int64) * tl.load(p_ptr + c).to(tl.int64) + (1 << (K - 1))) >> K
    tl.store(out_ptr + c * HW + offs, r.to(tl.int32), mask=m)
    tl.atomic_max(amax_ptr, tl.max(tl.abs(x), axis=0))
    tl.atomic_max(amax_ptr + 1, tl.minimum(tl.max(tl.abs(r), axis=0), 2147483647).to(tl.int32))


def mul_shift(x, p, k):
    """x: int32 (1, C, H, W); p: (1, C, 1, 1) integer; returns (int32 out, int32 [max|x|, max|out|])."""
    _, C, H, W = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    amax = torch.zeros(2, dtype=torch.int32, device=x.device)
    BLOCK = 2048
    _mul_shift_kernel[(C, triton.cdiv(H * W, BLOCK))](x, p.reshape(C).contiguous(), out, amax, H * W, K=k,
                                                       BLOCK=BLOCK, num_warps=4)
    return out, amax


# int32 fixed point (units 2^-fa) -> float16 / float32, rounding exactly like torch's x.double() / 2^fa .to(dtype):
# torch converts float64 -> float16 through float32 (two round-to-nearest steps), so the kernel does the same
@triton.jit
def _to_float_kernel(x_ptr, out_ptr, n, SCALE: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x_ptr + offs, mask=m, other=0).to(tl.float64) * SCALE
    if HALF:
        tl.store(out_ptr + offs, v.to(tl.float32).to(tl.float16), mask=m)
    else:
        tl.store(out_ptr + offs, v.to(tl.float32), mask=m)


def to_float(x, fa, dtype):
    assert x.dtype == torch.int32 and dtype in (torch.float16, torch.float32)
    x = x.contiguous()
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    n = x.numel()
    BLOCK = 4096
    _to_float_kernel[(triton.cdiv(n, BLOCK),)](x, out, n, SCALE=2.0 ** -fa, HALF=dtype == torch.float16, BLOCK=BLOCK)
    return out
