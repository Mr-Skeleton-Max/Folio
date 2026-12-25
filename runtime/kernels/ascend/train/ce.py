"""Full-vocabulary training on Ascend. The logits buffer becomes dLogits."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
from fast53 import TokenLoss
from fusion35 import launch, library
from torch.nn import functional as F


@lru_cache(None)
def kernel():
    library()
    fn = ctypes.CDLL(
        str(Path(__file__).with_name("libfolio_train.so"))
    ).aclrtlaunch_folio_ce
    fn.argtypes = library().aclrtlaunch_align35_forward.argtypes
    fn.restype = ctypes.c_uint32
    return fn


def cross_entropy(scores, target, total):
    """Consume contiguous private logits. IDs must be in [0, 32000), with no ignore index."""
    n = len(scores)
    assert scores.shape == (n, 32000) and scores.dtype == torch.bfloat16
    assert target.shape == (n,) and target.device == scores.device
    labels = target.float()[:, None].expand(-1, 8).contiguous()
    result = scores.new_empty((n, 8), dtype=torch.float32)
    launch(kernel(), scores.view(torch.float32), labels, result, n, total)
    return result[:, 0].sum() / total


class Fused(TokenLoss):
    @staticmethod
    def forward(ctx, x, w, target, tile):
        n = len(x)
        dx = torch.empty_like(x)
        dw = torch.zeros_like(w, dtype=torch.float32)
        loss = x.new_zeros((), dtype=torch.float32)
        for i in range(0, n, tile):
            sl = slice(i, i + tile)
            h = x[sl]
            dz = F.linear(h, w)
            loss.add_(cross_entropy(dz, target[sl], n))
            dx[sl].copy_(dz @ w)
            dw.add_(dz.T @ h)
            del dz
        ctx.save_for_backward(dx, dw.bfloat16())
        return loss


if __name__ == "__main__":
    import sys

    from stack import setup

    setup(int(sys.argv[1]))
    torch.manual_seed(919)
    for n in (1, 511, 512, 2049):
        x = (torch.randn(n, 32000) * 4).bfloat16().npu()
        y = torch.randint(32000, (n,)).npu()
        z = x.clone().requires_grad_()
        f = F.cross_entropy(z.float(), y)
        grad = torch.autograd.grad(f, z)[0]
        v = cross_entropy(x, y, n)
        err = (grad - x).float().norm() / grad.float().norm()
        print(n, f.item(), v.item(), err.item(), flush=True)
        assert abs(float(f - v)) < 2e-5 and err < 1e-4
