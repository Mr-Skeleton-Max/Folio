"""The lower reader preserves the matmul reduction order for subsequent addressing.
Both blocks share the same fused 65 + 16 sparse attention backward.
"""

from functools import lru_cache

import torch
from cold53 import Scores, values
from torch.nn import functional as F

from .native import launch


@lru_cache(2)
def static(t, dev):
    j = torch.arange(128, device=dev, dtype=torch.int32)
    delta = 64 + j[:64, None] - j
    pos = torch.arange(0, t, 64, device=dev, dtype=torch.int32)[:, None] + j - 64
    return (
        ((delta < 0) | (delta > 64))[None] | (pos[:, None, :] < 0),
        delta.flatten().clamp_min(0),
        j[:4],
    )


def adjacent(z):
    zz = z.view(-1, 64, 256)
    return torch.cat((F.pad(zz[:-1], (0, 0, 0, 0, 1, 0)), zz), 1)


def lower_forward(self, a, k, v, q, chosen, conf):
    b, t, _ = k.shape
    hotmask, delta, j = static(t, k.device)

    def group(z):
        return adjacent(z).view(-1, 128, 4, 64).transpose(1, 2).float()

    aq = a.reshape(-1, 64, 4, 64).transpose(1, 2).float()
    qc, qp = aq.chunk(2, -1)
    kc, kp = group(k).chunk(2, -1)
    decay = self.decay.index_select(0, delta).reshape(64, 128, 4).permute(2, 0, 1)
    hot = (qc @ kc.transpose(-2, -1) + (qp @ kp.transpose(-2, -1)) * decay) * 0.125
    hot = hot.masked_fill(hotmask[:, None], -1e4).transpose(1, 2).reshape(b, t, 4, 128)
    nextpos = chosen.int() + 1
    start = (nextpos.float() * 0.25).int() * 4
    pos = start[..., None] + j
    valid = (nextpos[..., None] > 0) & (pos < q.int()[None, :, None, None] - 64)
    pos = pos.masked_fill(~valid, -1).view(t, 16)
    idx = pos.float()
    d = q.int()[:, None] - pos.clamp_min(0)
    fade = self.decay.index_select(0, d.flatten()).reshape(1, t, 16, 4)
    pair = Scores.apply(k.view(-1, 256).float(), a.reshape(-1, 256).float(), idx)
    c, p = pair.view(b, t, 16, 4, 2).unbind(-1)
    focus = (nextpos - start)[..., None] == j
    bias = (
        self.cold
        + self.scale_conf * conf[..., None, None]
        + self.offset * focus[..., None].float()
    ).flatten(2, 3)
    score = ((c + p * fade) * 0.125 + bias).masked_fill((pos < 0)[..., None], -1e4)
    w = torch.cat((hot, score.transpose(2, 3)), -1).softmax(-1)
    hw = w[..., :128].reshape(-1, 64, 4, 128).transpose(1, 2)
    y = (hw @ group(v)).transpose(1, 2).reshape(b, t, 4, 64)
    remote = values(v, w[..., 128:].transpose(2, 3), idx)
    return (y + remote).bfloat16(), remote[:, :, 0], w


@lru_cache(4)
def _geometry(decay, version):
    # Decay is a model buffer. A checkpoint restore invalidates both tables.
    hot, delta, _ = static(8192, decay.device)
    mask = decay.new_zeros((2, 64, 128))
    mask.masked_fill_(torch.stack((hot[1], hot[0])), float("-inf"))
    scale = decay.index_select(0, delta).view(64, 128, 4).permute(2, 0, 1)
    return torch.cat((scale, mask)), decay.flip(0)


def matrix_forward(self, a, k, v, m, p):
    geometry, reverse = _geometry(self.decay, self.decay._version)
    aq = m.new_empty((1024, 64, 32))
    kp = m.new_empty((1024, 128, 32))
    vp = m.new_empty((512, 128, 64))
    launch("hot_pack", (a, k, v, aq, kp, vp), 8192)
    # Two 32-wide products per head, one for each Split Horizon component.
    pair = torch.bmm(aq, kp.transpose(1, 2))
    hot = m.new_empty((512, 64, 128))
    launch("hot_score", (pair, geometry, hot), 512)
    hot = hot.view(128, 4, 64, 128).transpose(1, 2).reshape(1, 8192, 4, 128)
    idx = m.new_empty((8192, 16))
    scores = m.new_empty((1, 8192, 16, 4))
    launch("pages_exact", (a, k, m, p, reverse, idx, scores), 8192)
    # Normalize local and remote entries together. The existing sparse
    # backward consumes these same weights and the original page order.
    w = torch.cat((hot, scores.transpose(2, 3)), -1).softmax(-1)
    hw = w[..., :128].reshape(-1, 64, 4, 128).transpose(1, 2)
    y = (
        torch.bmm(hw.reshape(512, 64, 128), vp)
        .view(128, 4, 64, 64)
        .transpose(1, 2)
        .reshape(1, 8192, 4, 64)
    )
    remote = values(v, w[..., 128:].transpose(2, 3), idx)
    return (y + remote).bfloat16(), remote[:, :, 0], w


class Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, k, v, chosen, conf, bias, offset, self, q, exact):
        if (
            a.shape != (1, 8192, 4, 64)
            or k.shape != (1, 8192, 256)
            or v.shape != k.shape
            or chosen.shape != (1, 8192, 4)
            or conf.shape != chosen.shape
            or self.decay.shape != (8192, 4)
            or any(z.dtype != torch.bfloat16 for z in (a, k, v))
            or any(
                z.dtype != torch.float32
                for z in (conf, self.decay, bias, offset, self.scale_conf)
            )
        ):
            raise ValueError("unexpected 8k sparse reader layout")
        m = torch.cat((chosen.float(), conf), -1)
        # Four floats of alignment after parameters, eight guard values
        # for a vector load at the end of the reversed decay table.
        p = F.pad(
            torch.cat(
                (bias, self.scale_conf, offset, bias, self.decay.T.flip(1).reshape(-1))
            ),
            (0, 8),
        )
        if exact == 2:
            if any(t.shape != (4,) for t in (bias, offset, self.scale_conf)):
                raise ValueError("expected four heads")
            y, head, w = matrix_forward(self, a, k, v, m, p)
        elif exact:
            y, head, w = lower_forward(self, a, k, v, q, chosen, conf)
        else:
            w = p.new_empty((1, 8192, 4, 88))
            y = torch.empty_like(a)
            head = p.new_empty((1, 8192, 64))
            launch("sparse_read", (a, k, v, m, p, y, head, w), 88, 0)
        ctx.save_for_backward(a, k, v, m, p, w)
        return y, head

    @staticmethod
    def backward(ctx, dy, dh):
        a, k, v, m, p, w = ctx.saved_tensors
        g = torch.cat((dy.flatten(2).float(), dh), -1)
        n = 8192 * 256
        grads = p.new_zeros(n * 3 + 8192 * 32)
        launch("sparse_read", (a, k, v, m, p, g, grads, w), w.shape[-1], 1)
        da, dk, dv = grads[: 3 * n].bfloat16().view(3, 1, 8192, 256).unbind(0)
        rest = grads[3 * n :].view(8192, 4, 8)
        # Reduce the contiguous eight-lane records before selecting parameters.
        # Slicing each scalar first launches a full strided gather per gradient.
        dc = rest.sum(1)[None, :, :4]
        params = rest.sum(0)
        return (
            da.view_as(a),
            dk,
            dv,
            None,
            dc,
            params[:, 4].contiguous(),
            params[:, 5].contiguous(),
            None,
            None,
            None,
        )


def read(layer, a, k, v, chosen, conf, q, lower):
    return Read.apply(a, k, v, chosen, conf, layer.cold, layer.offset, layer, q, lower)
