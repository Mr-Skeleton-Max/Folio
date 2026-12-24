"""Explicit native SwiGLU and RMSNorm adjoints. Keep just the residual input."""

from contextlib import contextmanager
import torch, torch_npu
import torch.nn.functional as F
from stack import linear, norm
import storage54, rebuild55, advanced


class FF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, gamma, u, v):
        ctx.save_for_backward(h, gamma, u, v)
        x = torch_npu.npu_rms_norm(h, gamma, epsilon=1e-6)[0]
        return F.linear(torch_npu.npu_swiglu(F.linear(x, u), dim=-1), v)

    @staticmethod
    def backward(ctx, g):
        h, gamma, u, v = ctx.saved_tensors
        x, r = torch_npu.npu_rms_norm(h, gamma, epsilon=1e-6)
        a = F.linear(x, u)
        z = torch_npu.npu_swiglu(a, dim=-1)
        du = torch.ops.npu.npu_swiglu_backward(g @ v, a, -1)
        dv = g.flatten(0, 1).T @ z.flatten(0, 1)
        dw = du.flatten(0, 1).T @ x.flatten(0, 1)
        dh, dgamma = torch.ops.npu.npu_rms_norm_backward(du @ u, h, gamma, r)
        return dh, dgamma.to(gamma.dtype), dw, dv


def tail(h, layer):
    return h + FF.apply(
        h,
        layer.ffn.bfloat16(),
        layer.gate.weight.bfloat16(),
        layer.down.weight.bfloat16(),
    )


def combine(self, x, y, cold):
    layer = self.net.layers[-1]
    res = tail(x + linear(y.view_as(x), layer.out), layer)
    z = norm(res, self.net.final)
    result = (z.float() + F.pad(cold * self.gain / 0.16, (0, 192))).bfloat16()
    return (result, res) if hasattr(self, "_lower_storage54") else result


def feed(self, x, layout):
    b, t, c = x.shape
    q, k, v = (
        linear(norm(x, self.attn), self.qkv).view(b, t, 3, self.h, self.d).unbind(2)
    )
    y = layout.apply(norm(q, self.q), norm(k, self.k), v.contiguous())
    return tail(x + linear(y.view(b, t, c), self.out), self)


@contextmanager
def direct(style):
    saved = storage54.combine, advanced.feed, rebuild55.finish
    try:
        if "n" in style:
            storage54.combine = combine
            advanced.feed = feed
            rebuild55.finish = tail
        yield
    finally:
        storage54.combine, advanced.feed, rebuild55.finish = saved
