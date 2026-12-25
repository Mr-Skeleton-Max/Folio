"""Exclusive per-token affine scans for the 8192-token resident path."""

import torch
from fusion35 import Filter
from torch.nn import functional as F

from .native import launch, normalize
from .queued import Align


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


def state(layer, history, group, *, tiled=False):
    tokens, order, undo = group
    v = _Order.apply(history.flatten(0, 1), order, undo)
    same = (
        tokens
        if tiled
        else F.pad(tokens[1:] == tokens[:-1], (1, 0)).float()[:, None, None]
    )
    m = _Previous.apply(v, layer.rate(), same)
    weight = _write(layer, v, m) if tiled else layer.write(v, m, normalize=normalize)
    trace = _Previous.apply(v, weight, same)
    x = _Order.apply(trace[:, 0], undo, order)
    return normalize(x.view_as(history), dim=-1, eps=1e-5)


class Moments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, u):
        if u is None:
            shape = (1, 8192, 96)
            if x.shape != shape or m.shape != shape:
                raise ValueError("unexpected alignment shape")
        elif x.shape != (8192, 96) or m.shape != (8192, 4, 96) or u.shape != m.shape:
            raise ValueError("unexpected write inputs")
        if any(t.dtype != torch.float32 for t in (x, m, u) if t is not None):
            raise TypeError("moments require FP32")
        y = x.new_empty((512, 2, 16, 4) if u is not None else (512, 3, 16))
        launch(
            "moments",
            (x, m, u if u is not None else x, y),
            8192,
            2 if u is not None else 0,
        )
        ctx.save_for_backward(x, m, u)
        return y

    @staticmethod
    def backward(ctx, g):
        x, m, u = ctx.saved_tensors
        a = torch.empty_like(x)
        b = torch.empty_like(m)
        c = torch.empty_like(u) if u is not None else x
        launch(
            "moments",
            (x, m, u if u is not None else x, g.contiguous(), a, b, c),
            8192,
            3 if u is not None else 1,
        )
        return a, b, c if u is not None else None


def _write(self, v, m):
    if self.intervene == "blind":
        return self.write(v, m, normalize=normalize)
    d = normalize(m, dim=-1, eps=1e-5)
    a = Moments.apply(v, m, d).transpose(1, 2).reshape(8192, 8)
    b = torch.bmm(d, d.transpose(1, 2)).flatten(1)
    z = torch.cat([a, b], -1)
    return (
        self.base + self.slope * z[:, :4].mean(-1, keepdim=True) + self.judge(z)
    ).sigmoid()[:, None]


def align(self, h, hist, mem):
    q, g = Align.apply(h, self.unit, self.second.weight, self.gate.weight)
    query = mem + 0.12 * normalize(q, dim=-1)
    stats = Moments.apply(hist, mem, None).transpose(1, 2).reshape(1, 8192, 3)
    gates = g + self.affinity(stats)
    values = torch.stack((hist, query), 2) * gates.exp()[..., None]
    taps = self.sign[:, None, :] * self.lag.exp()[..., None]
    pooled = Filter.apply(values.flatten(2), taps.flatten(1))
    key, ask = normalize(pooled.view(1, 8192, 2, 96), dim=-1, eps=1e-5).unbind(2)
    return key, ask, None
