"""Keep native inputs for the local part of the sparse final reader."""

from contextlib import contextmanager
import torch
from torch.nn import functional as F
import overlap


def grouped(z, ix):
    return z.index_select(1, ix).reshape(-1, 128, 4, 64).transpose(1, 2).float()


def undo(g, z, ix, adjacent=False):
    if adjacent:
        # The two 64-row halves overlap once. The preceding chunk owns
        # the left halo, and all remapped remote rows get zero local gradient.
        dg = g.transpose(1, 2).reshape(-1, 128, 256).to(z.dtype)
        n = len(dg) * 64
        prefix = 64 if z.size(1) > n else 0
        prev, cur = dg[:, :64], dg[:, 64:]
        y = z.new_zeros(z.shape)
        y[0, prefix : prefix + n - 64].view(-1, 64, 256).copy_(cur[:-1] + prev[1:])
        y[0, prefix + n - 64 : prefix + n].copy_(cur[-1])
        if prefix:
            y[0, :prefix].copy_(prev[0])
        return y
    dg = g.transpose(1, 2).reshape(1, -1, 256).to(z.dtype)
    return z.new_zeros(z.shape).index_add_(1, ix, dg)


def query(a):
    return a.reshape(-1, 64, 4, 64).transpose(1, 2).float().chunk(2, -1)


class HotScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, k, ix, decay, adjacent=False):
        ctx.adjacent = adjacent
        ctx.save_for_backward(a, k, ix, decay)
        qc, qp = query(a)
        kc, kp = grouped(k, ix).chunk(2, -1)
        return (qc @ kc.transpose(-2, -1) + (qp @ kp.transpose(-2, -1)) * decay) * 0.125

    @staticmethod
    def backward(ctx, g):
        a, k, ix, decay = ctx.saved_tensors
        qc, qp = query(a)
        kc, kp = grouped(k, ix).chunk(2, -1)
        gc = g * 0.125
        gp = gc * decay
        da = torch.cat((gc @ kc, gp @ kp), -1).transpose(1, 2).reshape_as(a).to(a.dtype)
        dk = torch.cat((gc.transpose(-2, -1) @ qc, gp.transpose(-2, -1) @ qp), -1)
        if getattr(ctx, "adjacent", False):
            return da, undo(dk, k, ix, True), None, None, None
        return da, undo(dk, k, ix), None, None


def weight(w):
    return w[..., :128].contiguous().view(-1, 64, 4, 128).transpose(1, 2)


class HotPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, v, ix, adjacent=False):
        ctx.adjacent = adjacent
        ctx.save_for_backward(w, v, ix)
        return weight(w) @ grouped(v, ix)

    @staticmethod
    def backward(ctx, g):
        w, v, ix = ctx.saved_tensors
        dw = (
            (g @ grouped(v, ix).transpose(-2, -1))
            .transpose(1, 2)
            .reshape(1, -1, 4, 128)
        )
        dv = weight(w).transpose(-2, -1) @ g
        if getattr(ctx, "adjacent", False):
            return F.pad(dw, (0, 16)), undo(dv, v, ix, True), None, None
        return F.pad(dw, (0, 16)), undo(dv, v, ix), None


def read(self, bank, chosen, conf, mode, history=None):
    x, a, k, v, q = bank
    b, t, _ = x.shape if history is not None else k.shape
    m = len(q)
    assert mode == "joint" and self.fixed_reader and t % 64 == 0 and m in (t, t - 1)
    # Each group reads its own 64 keys plus 64 predecessors.  The mask
    # cuts this 128-column rectangle back to the exact 65-key triangle band.
    dev = k.device
    j = torch.arange(128, device=dev)
    delta = 64 + j[:64, None] - j
    hotpos = torch.arange(0, t, 64, device=dev)[:, None] + j - 64
    hotmask = ((delta < 0) | (delta > 64))[None] | (hotpos[:, None, :] < 0)
    if history is not None and history.s:
        hotmask = ((delta < 0) | (delta > 64))[None]
        ix = (hotpos + 64).flatten()
    else:
        ix = hotpos.flatten().clamp_min(0)

    assert m == t and b == 1 and self.use_cold
    decay = (
        self.decay.index_select(0, delta.flatten().clamp_min(0))
        .reshape(64, 128, 4)
        .permute(2, 0, 1)
    )
    assert not decay.requires_grad
    args = (True,) if getattr(history, "fused_replay", False) else ()
    hot = HotScores.apply(a, k, ix, decay, *args)
    hot = hot.reshape(b, -1, 4, 64, 128).masked_fill(hotmask[:, None], -1e4)
    hot = hot.transpose(2, 3).reshape(b, t, 4, 128)[:, :m]
    coldpos = self.positions(q, chosen, mode)[:, :, 65:]
    safe = coldpos.clamp_min(0)
    d = (q[None, :, None] - safe).clamp_min(0)
    if history is None:
        decay = self.decay.index_select(0, d.flatten()).reshape(b, m, 16, 4)
    else:
        decay = torch.exp2(-d.float()[..., None] / history.tau)
        coldpos = history.remap
    from cold53 import scores, values

    score, idx = scores(a, k, coldpos, decay)
    score = (score + self.prior(chosen, conf)).masked_fill(
        (coldpos < 0)[..., None], -1e4
    )
    w = torch.cat((hot, score.transpose(2, 3)), -1).softmax(-1)
    y = HotPool.apply(w, v, ix, *args).transpose(1, 2).reshape(b, t, 4, 64)
    remote = values(v, w[..., 128:].transpose(2, 3), idx)
    return self.combine(x, (y + remote).bfloat16(), remote[:, :, 0])


@contextmanager
def compact_hot(style):
    old = overlap.contiguous_read
    try:
        if "h" in style:
            overlap.contiguous_read = read
        yield
    finally:
        overlap.contiguous_read = old
