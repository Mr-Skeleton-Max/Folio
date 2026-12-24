"""Matched attention stacks. FP32 master weights, BF16 dense layers and attention."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from horizon import Layout, plan


try:
    import torch_npu
except ModuleNotFoundError as exc:
    if exc.name != "torch_npu":
        raise
    torch_npu = None


def setup(card):
    torch.npu.set_device(card)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.set_num_threads(2)


def norm(x, w):
    if x.device.type != "npu":
        z = x.float()
        return (z * (z.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w).to(x.dtype)
    return torch_npu.npu_rms_norm(x.contiguous(), w.to(x.dtype), epsilon=1e-6)[0]


def linear(x, layer):
    return F.linear(x, layer.weight.bfloat16() if x.device.type == "npu" else layer.weight.to(x.dtype))


def swiglu(x, dim=-1):
    if x.device.type == "npu":
        return torch_npu.npu_swiglu(x, dim=dim)
    a, b = x.chunk(2, dim)
    return F.silu(a) * b


class Block(nn.Module):
    def __init__(self, c, h, m, depth):
        super().__init__()
        self.h, self.d = h, c // h
        self.attn = nn.Parameter(torch.ones(c))
        self.ffn = nn.Parameter(torch.ones(c))
        self.q = nn.Parameter(torch.ones(c // h))
        self.k = nn.Parameter(torch.ones(c // h))
        self.qkv = nn.Linear(c, 3 * c, bias=False)
        self.out = nn.Linear(c, c, bias=False)
        self.gate = nn.Linear(c, 2 * m, bias=False)
        self.down = nn.Linear(m, c, bias=False)
        for layer in (self.qkv, self.out, self.gate, self.down):
            nn.init.normal_(
                layer.weight, std=0.02 / (math.sqrt(2 * depth) if layer in (self.out, self.down) else 1)
            )

    def forward(self, x, layout):
        b, t, c = x.shape
        q, k, v = linear(norm(x, self.attn), self.qkv).view(b, t, 3, self.h, self.d).unbind(2)
        y = layout.apply(norm(q, self.q), norm(k, self.k), v.contiguous())
        x = x + linear(y.view(b, t, c), self.out)
        z = torch_npu.npu_swiglu(linear(norm(x, self.ffn), self.gate), dim=-1)
        return x + linear(z, self.down)


class Stack(nn.Module):
    def __init__(self, pattern, seed=173, c=256, h=4, m=704):
        super().__init__()
        torch.manual_seed(seed)
        self.h, self.d, self.pattern = h, c // h, pattern
        self.embed = nn.Embedding(32000, c)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(Block(c, h, m, len(pattern)) for _ in pattern)
        self.final = nn.Parameter(torch.full((c,), 2.0))
        if "D" in pattern:
            from delta_ascend import DeltaBlock
            assert (c, h, m) == (256, 4, 704)
            # Initialize the shared embedding and last full block identically to L/W.
            for i, kind in enumerate(pattern):
                if kind == "D":
                    self.layers[i] = DeltaBlock(c, h, 352, len(pattern))

    def forward(self, ids, layouts, span, answers=1):
        x = self.embed(ids).bfloat16()
        for kind, layer in zip(self.pattern, self.layers):
            x = layer(x, layouts[kind])
        x = x[:, -span:]
        if span > 1:
            x = x.reshape(x.size(0), -1, 16, x.size(-1))[:, :, -answers:]
        x = x.contiguous().view(-1, x.size(-1))
        return linear(norm(x, self.final), self.embed).float()


@lru_cache(maxsize=2)
def static_layout(kind, b, t, w, u, compact, h, d, device):
    # Only fixed causal and fixed sliding masks are independent of token identities.
    assert kind in ("W", "F")
    packed = plan(torch.zeros(b, t, dtype=torch.long), kind, w, u, compact)
    return Layout(packed, h, d, device)


def prepare(ids, pattern, w, u, compact=True, reuse_static=False):
    return {
        k: (k, *ids.shape, w, u, compact) if reuse_static and k in ("W", "F") else plan(ids, k, w, u, compact)
        for k in set(pattern) if k != "D"
    }


def transfer(packed, model):
    device = model.final.device
    layouts = {
        k: static_layout(*data, model.h, model.d, device)
        if isinstance(data, tuple)
        else Layout(data, model.h, model.d, device)
        for k, data in packed.items()
    }
    if "D" in model.pattern:
        layouts["D"] = None
    return layouts


def optimizer(model):
    return torch_npu.optim.NpuFusedAdamW(model.parameters(), lr=0.001, betas=(0.9, 0.95), weight_decay=0.01)


def update(model, opt, ids, packed, target, span):
    opt.zero_grad(set_to_none=False)
    y = model(ids.npu(), transfer(packed, model), span, target.size(-1) if target.ndim == 3 else 1)
    loss = F.cross_entropy(y, target.flatten().npu(), ignore_index=-100)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.detach(), grad
