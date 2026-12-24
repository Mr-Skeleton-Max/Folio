"""Gated DeltaNet with a parallel affine scan and a triangular block solve.

All state updates are causal, including across chunks. No CUDA or FLA dependency.
See cross_plan.md for the recurrent definition and the parameter matching rule.
"""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

mm = torch.bmm


@lru_cache(maxsize=16)
def constants(s, d, device, dtype):
    row = torch.arange(s)[:, None]
    lower = (row > row.T).to(device, dtype)
    return (
        lower,
        (row >= row.T).to(device, dtype),
        torch.eye(s).to(device, dtype),
        torch.eye(d).to(device, dtype),
    )


@lru_cache(maxsize=8)
def block_masks(s, device, dtype):
    i = torch.arange(s)
    pair = i[:, None] ^ i[None, :]
    # Each off-diagonal block joins adjacent diagonal blocks of equal size.
    return [(pair < 4).to(device, dtype)] + [
        ((pair >= size) & (pair < 2 * size)).to(device, dtype)
        for size in (1 << j for j in range(2, s.bit_length() - 1))
    ]


def unit_inverse(lower, eye):
    # Invert independent 4x4 blocks, then recursively merge [[A,0],[B,D]].
    # The new lower-left block is -D^-1 B A^-1. Keep the batch dense for NPU bmm.
    diagonal, *joins = block_masks(lower.shape[-1], lower.device, lower.dtype)
    block = lower * diagonal
    inv = eye - block
    inv = inv + mm(mm(block, block), inv)
    for mask in joins:
        inv = inv - mm(mm(inv, lower * mask), inv)
    return inv


def incoming(a, b, n):
    """Exclusive scan of state maps H -> A H + B in chronological order."""
    if n == 1:
        return torch.zeros_like(b)
    d, v = b.shape[-2:]
    # Collapse neighboring affine maps. Save the left map for reconstruction.
    left_a, right_a = a.view(-1, 2, d, d).unbind(1)
    left_b, right_b = b.view(-1, 2, d, v).unbind(1)
    if n == 2:
        even = torch.zeros_like(left_b)
        odd = left_b
    else:
        parent = mm(right_a, torch.cat((left_a, left_b), -1))
        pa, pb = parent.split((d, v), -1)
        even = incoming(pa.contiguous(), pb + right_b, n // 2)
        odd = left_b + mm(left_a, even)
    return torch.stack((even, odd), 1).reshape(-1, d, v)


class UnitSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lower, eye):
        inv = unit_inverse(lower, eye)
        ctx.save_for_backward(inv)
        return inv

    @staticmethod
    def backward(ctx, grad):
        # dY = -Y dL Y. Only the strictly lower entries are variable.
        (inv,) = ctx.saved_tensors
        trans = inv.transpose(1, 2)
        return -mm(mm(trans, grad), trans), None


def delta(q, k, v, beta, g, s=64):
    """[B,H,T,D], with scalar gates [B,H,T,1]. Inputs normalized before entry."""
    b, h, t, d = q.shape
    dv = v.shape[-1]
    assert t % s == 0 and t & (t - 1) == 0 and s & (s - 1) == 0
    q, k, v, beta, g = [x.reshape(-1, s, x.shape[-1]) for x in (q, k, v, beta, g)]
    tri, causal, eye, state_eye = constants(s, d, q.device, q.dtype)
    # Cumulative log decay stays in FP32 on device. Clip only the masked, noncausal half.
    log = g.cumsum(1)
    decay = (log - log.transpose(1, 2)).clamp_max(0).exp() * causal
    start = log.exp()
    end = log[:, -1:]
    tail = (end - log).exp()
    kk = mm(k, k.transpose(1, 2))
    solve = UnitSolve.apply(kk * beta * tri, eye) * decay
    joined = mm(solve, torch.cat((k * (beta * start), v * beta), -1))
    wk, uv = joined.split((d, dv), -1)
    if t == s:
        init = torch.zeros_like(uv)
        residual = uv
    else:
        prod = mm((k * tail).transpose(1, 2), joined)
        a, base = prod.split((d, dv), -1)
        carry = incoming(end.exp() * state_eye - a, base.contiguous(), t // s)
        init = mm(q * start, carry)
        residual = uv - mm(wk, carry)
    out = init + mm(mm(q, k.transpose(1, 2)) * decay, residual)
    return (out * d**-0.5).reshape(b, h, t, dv)


def short_conv(x, w):
    # Depthwise, with a separate causal kernel of length four for each channel.
    t = x.shape[1]
    pad = F.pad(x, (0, 0, 3, 0))
    weight = w.to(x.dtype)
    y = pad[:, :t] * weight[0]
    for i in (1, 2, 3):
        y = y + pad[:, i : i + t] * weight[i]
    return F.silu(y)


class DeltaBlock(nn.Module):
    def __init__(self, c, h, m, depth):
        super().__init__()
        self.h, self.d = h, c // h
        self.attn = nn.Parameter(torch.ones(c))
        self.ffn = nn.Parameter(torch.ones(c))
        self.qkv = nn.Linear(c, 4 * c, bias=False)
        self.ab = nn.Linear(c, 2 * h, bias=False)
        self.output_gate = nn.Linear(c, 2 * c, bias=False)
        self.out = nn.Linear(2 * c, c, bias=False)
        self.conv = nn.Parameter(torch.empty(4, 4 * c).uniform_(-0.5, 0.5))
        self.value_norm = nn.Parameter(torch.ones(2 * self.d))
        self.log_rate = nn.Parameter(
            torch.empty(h).uniform_(0, 16).clamp_min(1e-6).log()
        )
        dt = torch.exp(torch.empty(h).uniform_(math.log(0.001), math.log(0.1)))
        self.dt_bias = nn.Parameter(torch.expm1(dt).log())
        self.gate = nn.Linear(c, 2 * m, bias=False)
        self.down = nn.Linear(m, c, bias=False)
        for proj in [
            self.qkv,
            self.ab,
            self.output_gate,
            self.out,
            self.gate,
            self.down,
        ]:
            nn.init.normal_(
                proj.weight,
                std=0.02
                / (math.sqrt(2 * depth) if proj in (self.out, self.down) else 1),
            )

    def forward(self, x, layout=None):
        import torch_npu

        from stack import linear, norm

        b, t, c = x.shape
        y = norm(x, self.attn)
        q, k, v = short_conv(linear(y, self.qkv), self.conv).split((c, c, 2 * c), -1)
        a, beta = linear(y, self.ab).float().chunk(2, -1)
        g = -self.log_rate.exp() * F.softplus(a + self.dt_bias)

        def heads(z):
            return z.view(b, t, self.h, -1).transpose(1, 2).contiguous().float()

        q, k, v = heads(q), heads(k), heads(v)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        z = delta(q, k, v, heads(beta.sigmoid()), heads(g))
        z = z.transpose(1, 2).contiguous().bfloat16()
        z = torch_npu.npu_rms_norm(z, self.value_norm.bfloat16(), epsilon=1e-5)[0]
        y = z.view(b, t, 2 * c) * F.silu(linear(y, self.output_gate))
        x = x + linear(y, self.out)
        y = torch_npu.npu_swiglu(linear(norm(x, self.ffn), self.gate), dim=-1)
        return x + linear(y, self.down)
