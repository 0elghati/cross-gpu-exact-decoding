"""Codec constants that upstream recomputes at load time on the model's device.
They are built once here and then loaded unchanged on every device."""
import math

import numpy as np
import torch

from src.models.entropy_models import EntropyCoder
from .fx import build_sigmoid_lut, build_wsilu_lut, build_rt16_wsilu_lut


def build(net, fa, fw, thres, lut_range=8, rt16=False):
    net = net.cpu().float()
    net.update(thres)  # upstream table construction, run once on CPU
    g = net.gaussian_encoder
    steps = np.arange(1, g.scale_level)
    s_k = np.exp(math.log(g.scale_min) + steps * (math.log(g.scale_max) - math.log(g.scale_min))
                 / (g.scale_level - 1))
    return {
        'fa': fa, 'fw': fw, 'lut_range': lut_range, 'thres': thres,
        # skip if scale > thres  <=>  scale_int > floor(thres * 2^fa)
        'thres_int': float(math.floor(thres * 2 ** fa)),
        # index k  <=>  scale >= s_k, with s_k the upstream log-spaced bin edges
        'index_edges': torch.tensor(np.ceil(s_k * 2 ** fa), dtype=torch.float64),
        'lut': (build_rt16_wsilu_lut if rt16 else build_wsilu_lut)(fa, lut_range),
        'rt16': rt16,
        'sig_lut': build_sigmoid_lut(fa),  # intra quant step, used by the exact feature loop
        'y_cdf': [np.array(a) for a in g.get_cdf_info()],
        'z_cdf': [np.array(a) for a in net.bit_estimator_z.get_cdf_info()],
    }


def install(net, t):
    """Replace net.update(): attach an entropy coder using the shipped tables."""
    ec = EntropyCoder()
    net.entropy_coder = ec
    g = net.gaussian_encoder
    g.entropy_coder, g.force_zero_thres = ec, t['thres']
    g.set_cdf_info(*(torch.as_tensor(a) for a in t['y_cdf']))
    g.cdf_group_index = ec.add_cdf(*t['y_cdf'])
    be = net.bit_estimator_z
    be.entropy_coder = ec
    be.set_cdf_info(*(torch.as_tensor(a) for a in t['z_cdf']))
    be.cdf_group_index = ec.add_cdf(*t['z_cdf'])
