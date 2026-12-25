"""U4 address table, distinct-page selection and continuous confidence adjoint."""

from functools import lru_cache

import fusion35
import torch
from match53 import Match
from torch.nn import functional as F
from train44 import kernels

from .gate import Gate
from .native import launch


@lru_cache(4)
def coeff(lo, hi):
    return torch.cat((lo, hi))


class Encode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keys, history, ask, coef, probes):
        if (
            keys.shape != (1, 8192, 288)
            or history.shape != (1, 8192, 96)
            or ask.shape != history.shape
            or coef.numel() != 192
            or any(z.dtype != torch.float32 for z in (keys, history, ask, coef))
        ):
            raise ValueError("unexpected U4 feature shapes")
        table = keys.new_empty((16384, 240))
        query = keys.new_empty((1, 8192, 96))
        b = keys.new_empty((2, 8192))
        q = keys.new_empty((8192, 8))
        launch(
            "encode_u4",
            (keys, history.contiguous(), ask.contiguous(), coef, table, query, b, q),
            8192,
            0,
        )
        if probes is not None:
            ids = probes.float()
        else:
            ids = keys.new_empty((1, 8192, 64))
            fusion35.launch(
                kernels().aclrtlaunch_route44, b, q, ids, 8192, 8192 | (8192 << 14)
            )
        ctx.mark_non_differentiable(ids)
        ctx.save_for_backward(keys)
        return table, query, ids

    @staticmethod
    def backward(ctx, g, dq, _):
        (keys,) = ctx.saved_tensors
        dx = torch.empty_like(keys)
        dh = torch.empty_like(dq, memory_format=torch.contiguous_format)
        da = torch.empty_like(dh)
        launch("encode_grad", (keys, g.contiguous(), dq.contiguous(), dx, dh, da), 8192)
        return dx, dh, da, None, None


class Rank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dots, prior, gate, thr, ids):
        n = dots.shape[1]
        assert (
            dots.shape == (1, 8192, 4, 64)
            and prior.shape == (1, 8192, 3)
            and ids.shape == (1, 8192, 64)
        )
        params = F.pad(torch.cat((gate.flatten(), thr.view(1))), (0, 6))
        out = dots.new_empty((1, n, 16))
        tape = dots.new_empty((n // 16, 6, 16, 64))
        launch("rank64", (dots, prior, params, ids, out, tape, dots, dots), n, 0)
        ctx.save_for_backward(dots, params, ids, out, tape)
        return out[:, :, :4].long(), out[:, :, 4:8]

    @staticmethod
    def backward(ctx, _, dc):
        dots, params, ids, out, tape = ctx.saved_tensors
        n = dots.shape[1]
        dx = torch.empty_like(dots)
        dp = dots.new_empty((n // 16, 13, 16))
        launch("rank64", (dots, dx, params, ids, out, tape, dc.contiguous(), dp), n, 1)
        prior = dp[:, :3].transpose(1, 2).reshape(1, n, 3)
        rest = dp[:, 3:].sum((0, 2))
        return dx, prior, rest[:9].clone().reshape(3, 3), -rest[9], None


def _rank(dots, prior, gate, thr, ids, projection, fused=False):
    from train44 import pick

    loc, s1, s2, sim = dots.unbind(2)
    sims = torch.stack((loc, 4 * s1, 4 * s2), -1)
    mix = (prior[:, :, None] + projection(sims, gate)).softmax(-1)
    loc = (mix * sims).sum(-1)
    arg = 18 * (sim - thr)
    logits = (48 * loc + F.softplus(arg)).masked_fill(ids < 0, -1e4)
    lh = logits.log_softmax(-1)
    if fused:
        out = dots.new_empty((1, 8192, 16))
        launch("choose64", (dots, ids, loc, lh, out), 8192)
        return out[:, :, :4].long(), out[:, :, 4:8], out, mix, loc, lh, arg
    slots = pick(ids, 4 * loc + sim)
    ix = slots.clamp_min(0)
    chosen = ids.gather(-1, ix).masked_fill(slots < 0, -1)
    conf = lh.gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
    return chosen.long(), conf, slots, mix, loc, lh, arg


class LowerRank(Rank):
    # Tiny differences in mixture arithmetic are amplified by the second
    # address quantizer. Preserve the original forward order in block one.

    @staticmethod
    def forward(ctx, dots, prior, gate, thr, ids, fused=False):
        chosen, conf, slots, mix, loc, lh, arg = _rank(
            dots, prior, gate, thr, ids, F.linear, fused
        )
        tape = (
            torch.cat(
                (mix.transpose(-1, -2), torch.stack((loc, lh.exp(), arg.sigmoid()), 2)),
                2,
            )
            .reshape(-1, 16, 6, 64)
            .transpose(1, 2)
            .contiguous()
        )
        out = slots if fused else F.pad(slots.float(), (8, 4))
        params = F.pad(torch.cat((gate.flatten(), thr.view(1))), (0, 6))
        ctx.save_for_backward(dots, params, ids, out, tape)
        return chosen, conf


class FusedLowerRank(LowerRank):
    @staticmethod
    def forward(ctx, dots, prior, gate, thr, ids):
        return LowerRank.forward(ctx, dots, prior, gate, thr, ids, True)


class ActiveMatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, i):
        if (
            t.shape != (16384, 240)
            or i.shape != (1, 8192, 64)
            or t.dtype != torch.float32
            or i.dtype != torch.float32
        ):
            raise ValueError("expected the 8k U4 table and 64 FP32 slots")
        y = t.new_empty((1, 8192, 4, 64))
        launch("match_slots", (t, i, y), 8192, 8192)
        ctx.save_for_backward(t, i)
        return y

    @staticmethod
    def backward(ctx, g):
        t, i = ctx.saved_tensors
        dx = torch.zeros_like(t)
        launch("match_deriv", (t, i, dx, g.contiguous()), 8192, 8192)
        return dx, None


def locate(layer, keys, history, ask, lower, q, *, tiled=False):
    # Exploration generates 112 or 160 slots by probing additional sign
    # buckets. Preserve every candidate and its ordinal. Pad only the last
    # similarity tile, then rank against the original, unpadded list.
    def match(tile):
        return (
            ActiveMatch.apply(table, tile) if tiled else Match.apply(table, tile, True)
        )

    probes = None
    if layer.explore:
        from train44 import candidates

        probes = candidates(layer, keys, history, ask, q)
    table, am, ids = Encode.apply(keys, history, ask, coeff(layer.lo, layer.hi), probes)
    layer.candidates = ids.long()
    prior = F.linear(am, layer.query_gate, layer.mix_bias)
    if probes is not None:
        parts = []
        for chunk in ids.split(64, -1):
            n = chunk.size(-1)
            tile = F.pad(chunk, (0, 64 - n), value=-1).contiguous()
            parts.append(match(tile)[..., :n])
        dots = torch.cat(parts, -1)
        return _rank(dots, prior, layer.sim_gate, layer.threshold, ids, Gate.apply)[:2]
    dots = match(ids)
    args = (dots, prior, layer.sim_gate, layer.threshold, ids)
    if lower and tiled:
        return FusedLowerRank.apply(*args)
    return (LowerRank if lower else Rank).apply(*args)
