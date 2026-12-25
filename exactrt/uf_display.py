"""Upstream DCVC-UF's fused display network (DMCHTSReconHeadProxy) for the exact codec's float display picture.

The display picture of each 8-frame chunk never feeds a table index or the carried reference, so it may run on
upstream's own fused CUTLASS kernels. Upstream's extension does not expose the proxy: apply
patches/uf_bind_recon_head.patch to uf/DCVC and rebuild its extension.
"""
import torch


class ReconProxy:
    def __init__(self, recon_head):
        from inference_extensions_cuda import DMCHTSReconHeadProxy
        # upstream hands its proxies the weights of an FP16 model converted with .to(memory_format=channels_last)
        # (test_video.finalize_model). That conversion restrides 1x1 weights too (stride(3) = C), which the
        # kernels use as a leading dimension; .contiguous(memory_format=...) would leave them unchanged.
        import copy
        m = copy.deepcopy(recon_head).to(memory_format=torch.channels_last)
        sd = {k: v.detach() for k, v in m.state_dict().items()}
        self._keep = m  # the proxy keeps references to these tensors
        self.p = DMCHTSReconHeadProxy()
        self.p.set_param(sd)
        self.shape, self.dtype = None, next(recon_head.parameters()).dtype

    def __call__(self, x):
        x = x.to(self.dtype).contiguous(memory_format=torch.channels_last)
        if self.shape != tuple(x.shape):  # buffers are sized per resolution
            self.out_buf = torch.empty((1, 3 * 64, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype,
                                       memory_format=torch.channels_last)
            self.x_buf = x.clone(memory_format=torch.channels_last)
            self.p.pre_allocate_tensors(self.x_buf, self.out_buf)
            self.shape = tuple(x.shape)
        frames, _ = self.p.forward(x)
        return frames


class LazyReconProxy:
    """Builds the proxy on first use, from the module's weights at that time (xuf.py casts the networks to FP16 after
    building the codec, and the proxy must copy the FP16 weights)."""

    def __init__(self, recon_head):
        self.m, self.p = recon_head, None

    def __call__(self, x):
        if self.p is None:
            assert next(self.m.parameters()).dtype == torch.float16, 'the upstream display kernels are FP16'
            self.p = ReconProxy(self.m)
        return self.p(x)
