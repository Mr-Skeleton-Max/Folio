"""Keep the exact 3-channel projection. Parallelize its long weight reduction."""

import torch
from torch.nn import functional as F


class Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        # Reduce the 3 x 3 outer products instead of one 3 x 524288
        # by 524288 x 3 GEMM that leaves almost all matrix cores idle.
        dw = (dy.unsqueeze(-1) * x.unsqueeze(-2)).reshape(-1, 9).sum(0).view(3, 3)
        return dy @ w, dw
