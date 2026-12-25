"""Exclusive per-token affine scans for the 8192-token resident path."""

import torch
from torch.nn import functional as F

from .native import launch, normalize


class _Order(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        # Each row occurs exactly once, so no scatter-add is necessary.
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


def _scan(x, w, same, heads, reverse):
    packed = x.new_empty((8192, heads, 104))
    out = x.new_empty((8192, heads, 96))
    flags = 2 if reverse else 0
    launch("state_scan", (x, w, same, packed), heads, flags)
    launch("state_scan", (packed, w, same, out), heads, flags + 1)
    return out


class _Previous(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, w, same):
        if (
            v.shape != (8192, 96)
            or same.shape != (8192, 1, 1)
            or w.shape not in ((1, 4, 1), (8192, 1, 1))
            or any(x.dtype != torch.float32 for x in (v, w, same))
        ):
            raise ValueError("expected four rates or one per-token write gate")
        heads = w.shape[1]
        if heads == 4:
            w = F.pad(w.flatten(), (0, 4))
        y = _scan(v, w, same, heads, False)
        m = F.pad(y[:-1], (0, 0, 0, 0, 1, 0)) * same
        ctx.save_for_backward(v, w, same, m)
        return m

    @staticmethod
    def backward(ctx, g):
        # y_i = w_i v_i + (1-w_i) m_i, with m_i = same_i y_(i-1).
        # The reverse pass returns dL/dy_(i-1) at row i. The final
        # kernel shifts it by one and sums dV over all time scales.
        v, w, same, m = ctx.saved_tensors
        heads = m.shape[1]
        dy = _scan(g.contiguous(), w, same, heads, True)
        dv = torch.empty_like(v)
        dw = v.new_empty(128, heads, 64)
        launch("state_grad", (dy, v, m, w, dv, dw), heads)
        if heads == 4:
            return dv, dw.sum((0, 2)).view(1, 4, 1), None
        return dv, dw.view(8192, 1, 1), None


def state(layer, history, group):
    tokens, order, undo = group
    v = _Order.apply(history.flatten(0, 1), order, undo)
    same = F.pad(tokens[1:] == tokens[:-1], (1, 0)).float()[:, None, None]
    m = _Previous.apply(v, layer.rate(), same)
    trace = _Previous.apply(v, layer.write(v, m, normalize=normalize), same)
    x = _Order.apply(trace[:, 0], undo, order)
    return normalize(x.view_as(history), dim=-1, eps=1e-5)
