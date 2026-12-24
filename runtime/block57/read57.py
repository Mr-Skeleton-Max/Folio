"""Replay a lower sparse reader from probabilities, mixed heads and the residual head."""

from contextlib import contextmanager
from types import SimpleNamespace
import torch, hot55, storage54
from hot55 import HotScores, HotPool


def saved(*values):
    return SimpleNamespace(saved_tensors=values)


class Reader(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, k, v, bias, ix, local, remote, idx, w, y, head):
        ctx.save_for_backward(a, k, v, ix, local, remote, idx, w)
        return y, head

    @staticmethod
    def backward(ctx, dy, dhead):
        a, k, v, ix, local, remote, idx, w = ctx.saved_tensors
        t = a.shape[1]
        g = dy.float()
        dg = g.reshape(-1, 64, 4, 64).transpose(1, 2)
        dw, dv, _ = HotPool.backward(saved(w, v, ix), dg)
        # The residual branch reads only head zero of the external contribution.
        gr = g.clone()
        gr[:, :, 0] += dhead
        wc = w[..., 128:].transpose(2, 3)
        weight = wc.unsqueeze(-1).expand(-1, -1, -1, -1, 2).reshape(-1, 16, 8)
        cv, cw, _ = storage54.SavedValues.backward(
            saved(v.reshape(-1, 256).contiguous(), weight, idx), gr.reshape(-1, 256)
        )
        dw[..., 128:] += cw.reshape(1, t, 16, 4, 2).sum(-1).transpose(2, 3)
        ds = torch._softmax_backward_data(dw, w, -1, w.dtype)
        # Masked entries carry exactly zero probability after masking with -1e4.
        dh = ds[..., :128].reshape(-1, 64, 4, 128).transpose(1, 2)
        da, dk, _, _ = HotScores.backward(saved(a, k, ix, local), dh)
        db = ds[..., 128:].transpose(2, 3)
        dc = torch.stack((db * 0.125, db * 0.125 * remote), -1).reshape(-1, 16, 8)
        ck, ca, _ = storage54.SavedScores.backward(
            saved(k.reshape(-1, 256).contiguous(), a.reshape(-1, 256), idx), dc
        )
        return (
            da + ca.view_as(a),
            dk + ck.view_as(k),
            dv + cv.view_as(v),
            db,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def read(self, bank, chosen, conf, mode, history=None):
    if history is None or history.block or history.s >= getattr(history, "cut", 0):
        return original(self, bank, chosen, conf, mode, history)
    x, a, k, v, q = bank
    t = len(q)
    if not history.reverse:
        # Capture operands of the existing pool and combine, leaving all forward operations intact.
        record = []
        pool = hot55.HotPool
        combine = self.combine

        class Capture:
            @staticmethod
            def apply(w, v, ix):
                record.append(w)
                return pool.apply(w, v, ix)

        def stash(x, y, head):
            record.extend((y, head))
            return combine(x, y, head)

        try:
            hot55.HotPool = Capture
            self.combine = stash
            result = original(self, bank, chosen, conf, mode, history)
        finally:
            self.combine = combine
            hot55.HotPool = pool
        if not hasattr(history, "saved_read"):
            history.saved_read = {}
            history.read_bytes = 0
        assert len(record) == 3
        buffers = []
        for z in record:
            h = torch.empty(z.shape, dtype=z.dtype, pin_memory=True)
            h.copy_(z.contiguous(), non_blocking=True)
            buffers.append(h)
            history.sent += h.nbytes
            history.read_bytes += h.nbytes
        history.saved_read[history.s] = buffers
        return result
    j = torch.arange(128, device=k.device)
    delta = 64 + j[:64, None] - j
    pos = torch.arange(0, t, 64, device=k.device)[:, None] + j
    ix = (pos if history.s else (pos - 64).clamp_min(0)).flatten()
    local = (
        self.decay.index_select(0, delta.flatten().clamp_min(0))
        .reshape(64, 128, 4)
        .permute(2, 0, 1)
    )
    safe = self.positions(q, chosen, mode)[:, :, 65:].clamp_min(0)
    dist = (q[None, :, None] - safe).clamp_min(0)
    remote = torch.exp2(-dist.float()[..., None] / history.tau)
    idx = history.remap.view(-1, 16).float()
    record = history.saved_read.pop(history.s)
    history.received += sum(h.nbytes for h in record)
    out, head = Reader.apply(
        a,
        k,
        v,
        self.prior(chosen, conf),
        ix,
        local,
        remote,
        idx,
        *(h.to(a.device, non_blocking=True) for h in record),
    )
    return self.combine(x, out, head)


original = hot55.read


@contextmanager
def replay(active):
    prev = hot55.read
    try:
        if active:
            hot55.read = read
        yield
    finally:
        hot55.read = prev
