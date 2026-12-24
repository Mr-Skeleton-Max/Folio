import torch
import torch_npu
from horizon import pos
from stack import Stack, linear, norm, prepare, transfer
from torch import nn
from torch.nn import functional as F
W = 64
P = 16

def select(h, ix):
    off = torch.arange(h.size(0), device=h.device)[:, None, None] * h.size(1)
    return (
        h.reshape(-1, h.size(-1))
        .index_select(0, (ix + off).flatten())
        .view(*ix.shape, h.size(-1))
    )

class Model(nn.Module):
    def __init__(self, mode, seed):
        super().__init__()
        self.shift = mode in ("ahead", "behind", "offset", "two", "four")
        self.minimum = {"two": 2, "four": 4}.get(mode, 0)
        if self.minimum:
            mode = "fixed"
        mode = {"ahead": "early", "behind": "late", "offset": "fixed"}.get(mode, mode)
        self.mode = mode
        self.net = Stack("WWWWF", seed=seed)
        if mode in ("early", "late"):
            raise ValueError(mode)
        c, s, tau, _ = pos(8192, 4, 64, 512)
        self.register_buffer("c", c[:, None].bfloat16())
        self.register_buffer("s", s[:, None].bfloat16())
        self.register_buffer(
            "decay", torch.exp2(-torch.arange(8192)[:, None] / tau).float()
        )
        self.register_buffer("near", torch.arange(-W, 1))
        self.register_buffer("inside", torch.arange(P))
    def rotate(self, x):
        a, b = x.chunk(2, -1)
        c = self.c[: x.size(1)]
        s = self.s[: x.size(1)]
        return torch.cat([a * c - b * s, b * c + a * s], -1)
    def finish(self, x, y):
        layer = self.net.layers[-1]
        z = x + linear(y.view_as(x), layer.out)
        y = torch_npu.npu_swiglu(linear(norm(z, layer.ffn), layer.gate), dim=-1)
        z = z + linear(y, layer.down)
        return linear(norm(z, self.net.final), self.net.embed).float()
