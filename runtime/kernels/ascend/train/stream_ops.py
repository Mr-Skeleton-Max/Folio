"""Adjoint for a gathered K/V bank, including overlap from earlier chunks."""

import torch
from advanced import gather
from scatter57 import scatter


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kv, flat, width, right):
        ctx.save_for_backward(flat, right)
        ctx.count = len(kv)
        return gather(kv, flat, width, right)

    @staticmethod
    def backward(ctx, dk, dv):
        flat, right = ctx.saved_tensors
        return scatter(dk, dv, right, flat, ctx.count), None, None, None
