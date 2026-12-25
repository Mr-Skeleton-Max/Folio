"""Exclusive per-token affine scans for resident 8k and 32k sequences."""

import torch
from torch.nn import functional as F

from .groups import ALIGN, STATE, submit
from .native import launch, normalize
from .queued import Align, L, check


class _Order(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, order, inverse):
        ctx.save_for_backward(inverse)
        return x.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        # Each row occurs exactly once, so no scatter-add is necessary.
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


def _scan(x, w, same, heads, reverse, extra=None):
    if len(x) == 32768:
        packed = x.new_empty((32768, heads, 104))
        middle = torch.empty_like(packed)
        out = x.new_empty((32768, heads, 96))
        flags = 3 if reverse else 0
        if extra is None:
            launch("initial_scan", (x, w, same, packed), heads, flags)
        else:
            launch("carry_scan", (x, w, same, packed, extra), heads, int(reverse))
        launch("initial_scan", (packed, w, same, middle), heads, flags + 1)
        launch("initial_scan", (middle, w, same, out), heads, flags + 2)
        return out
    packed = x.new_empty((8192, heads, 104))
    out = x.new_empty((8192, heads, 96))
    flags = 2 if reverse else 0
    launch("state_scan", (x, w, same, packed), heads, flags)
    launch("state_scan", (packed, w, same, out), heads, flags + 1)
    return out


class Carried(torch.autograd.Function):
    """Exclusive state for the write gate, inclusive state for future tiles."""

    @staticmethod
    def forward(ctx, v, rate, same, initial):
        n, heads, width = initial.shape
        if (
            n != 32768
            or width != 96
            or heads not in (1, 4)
            or v.shape != (n, width)
            or same.shape != (n, 1, 1)
            or rate.shape != ((1, 4, 1) if heads == 4 else (n, 1, 1))
            or any(a.dtype != torch.float32 for a in (v, rate, same, initial))
        ):
            raise ValueError("invalid state carry")
        w = F.pad(rate.flatten(), (0, 4)) if heads == 4 else rate
        y = _scan(v, w, same, heads, False, initial.contiguous())
        m = F.pad(y[:-1], (0, 0, 0, 0, 1, 0)) * same + initial
        ctx.save_for_backward(v, w, same, m)
        return m, y

    @staticmethod
    def backward(ctx, direct, future):
        v, w, same, m = ctx.saved_tensors
        n, heads, width = m.shape
        direct, future = direct.contiguous(), future.contiguous()
        z = _scan(direct, w, same, heads, True, future)
        dv = torch.empty_like(v)
        out = v.new_empty(n * heads * (1 + width))
        launch("carry_grad", (z, v, m, w, dv, out, future, direct), heads)
        dw = out[: n * heads].view(n // 64, heads, 64)
        drate = dw.sum((0, 2)).view(1, 4, 1) if heads == 4 else dw.view(n, 1, 1)
        return dv, drate, None, out[n * heads :].view_as(m)


class _Previous(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, w, same):
        if (
            len(v) not in (8192, 32768)
            or v.shape != (len(v), 96)
            or same.shape != (len(v), 1, 1)
            or w.shape not in ((1, 4, 1), (len(v), 1, 1))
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
        dw = v.new_empty(len(v) // 64, heads, 64)
        launch("state_grad", (dy, v, m, w, dv, dw), heads, int(len(v) == 32768))
        if heads == 4:
            return dv, dw.sum((0, 2)).view(1, 4, 1), None
        return dv, dw.view(len(v), 1, 1), None


def state(layer, history, group, *, tiled=False):
    if tiled and layer.intervene != "blind":
        return fused(layer, history, group)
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
        n = x.numel() // 96
        if n not in (8192, 32768):
            raise ValueError("expected 8k or 32k moments")
        if u is None:
            shape = (1, n, 96)
            if x.shape != shape or m.shape != shape:
                raise ValueError("unexpected alignment shape")
        elif x.shape != (n, 96) or m.shape != (n, 4, 96) or u.shape != m.shape:
            raise ValueError("unexpected write inputs")
        if any(t.dtype != torch.float32 for t in (x, m, u) if t is not None):
            raise TypeError("moments require FP32")
        y = x.new_empty((n // 16, 2, 16, 4) if u is not None else (n // 16, 3, 16))
        launch(
            "moments",
            (x, m, u if u is not None else x, y),
            n,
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
            x.numel() // 96,
            3 if u is not None else 1,
        )
        return a, b, c if u is not None else None


def _write(self, v, m):
    if self.intervene == "blind":
        return self.write(v, m, normalize=normalize)
    d = normalize(m, dim=-1, eps=1e-5)
    a = Moments.apply(v, m, d).transpose(1, 2).reshape(len(v), 8)
    b = torch.bmm(d, d.transpose(1, 2)).flatten(1)
    z = torch.cat([a, b], -1)
    return (
        self.base + self.slope * z[:, :4].mean(-1, keepdim=True) + self.judge(z)
    ).sigmoid()[:, None]


class State(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rate, same, order, undo, w, b, v, c, base, slope):
        check(x, torch.float32, 1, L, 96)
        check(rate, torch.float32, 1, 4, 1)
        check(same, torch.float32, L, 1, 1)
        check(order, torch.long, L)
        check(undo, torch.long, L)
        check(w, torch.float32, 48, 24)
        check(b, torch.float32, 48)
        check(v, torch.float32, 1, 48)
        check(c, torch.float32, 1)
        check(base, torch.float32)
        check(slope, torch.float32)
        params = F.pad(torch.stack((base, slope)), (0, 6))
        rate = F.pad(rate.flatten(), (0, 4))
        tape = x.new_empty(1088 * L)
        tmp = x.new_empty(800 * L)
        y = torch.empty_like(x)
        submit(STATE, x, rate, same, order, undo, w, b, v, c, params, tape, tmp, y)
        ctx.save_for_backward(x, rate, same, order, undo, w, b, v, c, params, tape, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, rate, same, order, undo, w, b, v, c, params, tape, y = ctx.saved_tensors
        tmp = x.new_empty(1762 * L)
        dx, dw, db, dv, dc = (torch.empty_like(t) for t in (x, w, b, v, c))
        dr = x.new_empty((128, 4, 64))
        dp = x.new_empty(())
        submit(
            STATE + 1,
            x,
            rate,
            same,
            order,
            undo,
            w,
            b,
            v,
            c,
            params,
            tape,
            tmp,
            y,
            dy.contiguous(),
            dx,
            dr,
            dw,
            db,
            dv,
            dc,
            dp,
        )
        return (
            dx,
            dr.sum((0, 2)).view(1, 4, 1),
            None,
            None,
            None,
            dw,
            db,
            dv,
            dc,
            dc.reshape(()).clone(),
            dp,
        )


def fused(
    layer,
    history,
    group,
):
    a, _, b = layer.judge
    return State.apply(
        history,
        layer.rate(),
        *group,
        a.weight,
        a.bias,
        b.weight,
        b.bias,
        layer.base,
        layer.slope,
    )


class AlignFilter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, g, hist, mem, w, taps):
        check(q, torch.float32, 1, L, 96)
        check(g, torch.float32, 1, L, 2)
        check(hist, torch.float32, 1, L, 96)
        check(mem, torch.float32, 1, L, 96)
        check(w, torch.float32, 2, 3)
        check(taps, torch.float32, 24, 192)
        tape = q.new_empty(296 * L + 23 * 192)
        tmp = q.new_empty(192 * L)
        y = q.new_empty(1, L, 2, 96)
        submit(ALIGN, q, g, hist, mem, w, taps, tape, y, tmp)
        ctx.save_for_backward(q, g, hist, mem, w, taps, tape, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        q, g, hist, mem, w, taps, tape, y = ctx.saved_tensors
        tmp = q.new_empty(576 * L + 23 * 192)
        dq, dg, dx, dm = (torch.empty_like(t) for t in (q, g, hist, mem))
        dw = q.new_empty(64, 2, 3)
        dt = q.new_empty(128, 24, 192)
        submit(
            ALIGN + 1,
            q,
            g,
            hist,
            mem,
            w,
            taps,
            tape,
            y,
            tmp,
            dy.contiguous(),
            taps.flip(0),
            dq,
            dg,
            dx,
            dm,
            dw,
            dt,
        )
        return dq, dg, dx, dm, dw.sum(0), dt.sum(0)


def align(self, h, hist, mem):
    q, g = Align.apply(h, self.unit, self.second.weight, self.gate.weight)
    taps = self.sign[:, None, :] * self.lag.exp()[..., None]
    key, ask = AlignFilter.apply(
        q, g, hist, mem, self.affinity.weight, taps.flatten(1)
    ).unbind(2)
    return key, ask, None
