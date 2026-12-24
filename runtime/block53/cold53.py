"""Sparse page projections. Fixed output sizes, no materialized 16 x 256 gathering."""

from functools import lru_cache
import torch
from fusion35 import launch
from match53 import lib


@lru_cache(None)
def ops():
    mod = lib()
    group = (mod.aclrtlaunch_dot53, mod.aclrtlaunch_pool53, mod.aclrtlaunch_add53)
    for f in group:
        f.argtypes = mod.aclrtlaunch_match53.argtypes
        f.restype = mod.aclrtlaunch_match53.restype
    return group


def dot(k, q, idx):
    n = len(idx)
    y = k.new_empty((n, 16, 8))
    launch(ops()[0], k, torch.cat((idx, q), 1), y, n, len(k))
    return y


def pool(k, w, idx):
    n = len(idx)
    y = k.new_empty((n, 256))
    launch(ops()[1], k, torch.cat((idx, w.flatten(1)), 1), y, n, len(k))
    return y


def add(k, q, w, idx):
    y = torch.zeros_like(k)
    launch(
        ops()[2], q.contiguous(), torch.cat((idx, w.flatten(1)), 1), y, len(idx), len(k)
    )
    return y


class Scores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, q, idx):
        ctx.save_for_backward(k, q, idx)
        return dot(k, q, idx)

    @staticmethod
    def backward(ctx, g):
        k, q, idx = ctx.saved_tensors
        return add(k, q, g, idx), pool(k, g, idx), None


class Values(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, w, idx):
        ctx.save_for_backward(v, w, idx)
        return pool(v, w, idx)

    @staticmethod
    def backward(ctx, g):
        v, w, idx = ctx.saved_tensors
        return add(v, g, w, idx), dot(v, g, idx), None


def scores(a, k, pos, decay):
    b, m, _ = pos.shape
    off = torch.arange(b, device=pos.device)[:, None, None] * k.shape[1]
    idx = (pos + off).masked_fill(pos < 0, -1).view(-1, 16).float()
    pair = Scores.apply(
        k.reshape(-1, 256).float().contiguous(), a.reshape(-1, 256).float(), idx
    )
    c, p = pair.view(b, m, 16, 4, 2).unbind(-1)
    return (c + p * decay) * 0.125, idx


def values(v, w, idx):
    b, m = w.shape[:2]
    weights = w.unsqueeze(-1).expand(-1, -1, -1, -1, 2).reshape(-1, 16, 8)
    return Values.apply(v.reshape(-1, 256).float().contiguous(), weights, idx).view(
        b, m, 4, 64
    )


def check():
    torch.manual_seed(1053)
    for p in (0.0, 0.25, 1.0):
        n, r = 317, 126
        k = torch.randn(r, 256).npu().requires_grad_(True)
        q = torch.randn(n, 256).npu().requires_grad_(True)
        w = torch.randn(n, 16, 8).npu().requires_grad_(True)
        idx = torch.randint(r, (n, 16)).masked_fill(torch.rand(n, 16) >= p, -1).npu()
        masked = (
            k[idx.clamp_min(0)]
            .reshape(n, 16, 8, 32)
            .masked_fill((idx < 0)[..., None, None], 0)
        )
        a = (masked * q.reshape(n, 1, 8, 32)).sum(-1)
        b = (masked * w[..., None]).sum(1).reshape(n, 256)
        sa = Scores.apply(k, q, idx.float())
        sb = Values.apply(k, w, idx.float())

        def grads(x, y):
            return torch.autograd.grad(
                (x * w.detach()).sum() + (y * q.detach()).sum(), (k, q, w)
            )

        diff = [
            (x - y).abs().max().item()
            for x, y in zip([a, b, *grads(a, b)], [sa, sb, *grads(sa, sb)])
        ]
        print("cold", p, diff, flush=True)
        assert max(diff) < 1e-4
