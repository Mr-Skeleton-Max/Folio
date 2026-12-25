"""U4 address table, distinct-page selection and continuous confidence adjoint."""

from functools import lru_cache

import fusion35
import torch
from match53 import Match
from torch.nn import functional as F
from train44 import kernels

from .gate import Gate
from .groups import SCORE, submit
from .native import launch


@lru_cache(4)
def coeff(lo, hi):
    return torch.cat((lo, hi))


@torch.no_grad()
def _explore(buckets, queries, ask, levels, probe):
    # A local 48-entry FIFO is striped over three lanes. Extra probes
    # revisit lanes 1 and 2, creating rank holes even after deduplication.
    # Recover the lane from the ordinal within each local bucket.
    if levels not in (1, 2) or probe.shape != (16,) or probe.dtype != torch.float32:
        raise ValueError("expected one or two sign probes")
    local = buckets[0]
    pos = torch.arange(8192, device=local.device, dtype=torch.int32)
    order = (local.int() * 8192 + pos + 536870912).view(torch.float32).argsort()
    ordered = local.index_select(0, order)
    start = F.pad(ordered[1:] != ordered[:-1], (1, 0), value=True)
    offset = torch.where(start, pos.float(), 0.0).cummax(0).values
    lane = (pos.float() - offset).remainder(3).index_select(0, order.float().argsort())
    # Use the original sort (including tie order) and all 16 coordinates.
    signs = ask[..., 48:64].unsqueeze(2)
    index = signs.abs().argsort(-1)[..., :levels]
    delta = probe.index_select(0, index.flatten()).view_as(index) * (
        1 - 2 * (signs.gather(-1, index) >= 0).float()
    )
    flips = F.pad(delta.flatten(2), (0, 8 - levels))
    ids = buckets.new_empty((1, 8192, 64 + levels * 48))
    launch("u4_explore", (buckets, queries, ids, lane, flips), 8192, levels)
    return ids


class Encode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keys, history, ask, coef, probes, tiled=False):
        ctx.count = len(ctx.needs_input_grad)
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
            ids = _explore(b, q, ask, *probes) if tiled else probes.float()
        else:
            ids = keys.new_empty((1, 8192, 64))
            if tiled:
                launch("u4_route", (b, q, ids), 8192)
            else:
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
        return (dx, dh, da, None, None, None)[: ctx.count]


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
        width = dots.size(-1)
        rows = 16 if width == 64 else 8
        dp = dots.new_empty((n // rows, 13, rows))
        launch(
            "rank64",
            (dots, dx, params, ids, out, tape, dc.contiguous(), dp),
            n,
            width if width != 64 else 1,
        )
        prior = dp[:, :3].transpose(1, 2).reshape(1, n, 3)
        rest = dp[:, 3:].sum((0, 2))
        return dx, prior, rest[:9].clone().reshape(3, 3), -rest[9], None


def _rank(dots, prior, gate, thr, ids, projection, fused=False, slots=None):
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
    if slots is None:
        slots = pick(ids, 4 * loc + sim)
    ix = slots.clamp_min(0)
    chosen = ids.gather(-1, ix).masked_fill(slots < 0, -1)
    conf = lh.gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
    return chosen.long(), conf, slots, mix, loc, lh, arg


def aligned_projection(x, w):
    return F.linear(F.pad(x, (0, 5)), F.pad(w, (0, 5)))


class LowerRank(Rank):
    # Tiny differences in mixture arithmetic are amplified by the second
    # address quantizer. Preserve the original forward order in block one.

    @staticmethod
    def forward(ctx, dots, prior, gate, thr, ids, fused=False, slots=None):
        width = dots.size(-1)
        if width not in (64, 112, 160):
            raise ValueError("unexpected candidate count")
        rows = 16 if width == 64 else 8
        project = F.linear if width == 64 else aligned_projection
        chosen, conf, slots, mix, loc, lh, arg = _rank(
            dots, prior, gate, thr, ids, project, fused, slots
        )
        tape = (
            torch.cat(
                (mix.transpose(-1, -2), torch.stack((loc, lh.exp(), arg.sigmoid()), 2)),
                2,
            )
            .reshape(-1, rows, 6, width)
            .transpose(1, 2)
            .contiguous()
        )
        out = slots if fused else F.pad(slots.float(), (8, 4))
        params = F.pad(torch.cat((gate.flatten(), thr.view(1))), (0, 6))
        ctx.save_for_backward(dots, params, ids, out, tape)
        return chosen, conf


class FusedLowerRank(LowerRank):
    @staticmethod
    def forward(
        ctx, dots, prior, gate, thr, ids, return_slots=False, fixed=None, record=None
    ):
        n = dots.shape[1]
        if (
            n not in (8192, 32768)
            or dots.shape != (1, n, 4, 64)
            or prior.shape != (1, n, 3)
            or ids.shape != (1, n, 64)
            or gate.shape != (3, 3)
            or thr.numel() != 1
            or any(t.dtype != torch.float32 for t in (dots, prior, gate, thr, ids))
        ):
            raise ValueError("unexpected lower-rank inputs")
        # Zero padding the channel axis lets the matrix unit load aligned
        # rows. The three-way softmax and log-softmax retain their widths.
        params = torch.nn.functional.pad(
            torch.cat((gate.flatten(), thr.view(1))), (0, 6)
        )
        if fixed is not None:
            if fixed.shape != (1, n, 4):
                raise ValueError("expected four recorded slots")
            out = F.pad(fixed.float(), (8, 4))
        else:
            out = dots.new_empty(1, n, 16)
        tape = dots.new_empty((n // 16, 6, 16, 64))
        workspace = dots.new_empty(15 * 8192 * 64 + 24)
        # All scores reference the full history. Only independent queries
        # are partitioned to reuse the 8k matrix group.
        for start in range(0, n, 8192):
            tile = slice(start, start + 8192)
            submit(
                SCORE + int(fixed is not None),
                dots[:, tile],
                prior[:, tile],
                params,
                ids[:, tile],
                out[:, tile],
                tape[start // 16 : start // 16 + 512],
                workspace,
            )
        if record is not None:
            record.extend((dots, params, out, tape))
        else:
            ctx.save_for_backward(dots, params, ids, out, tape)
        if return_slots:
            return out[:, :, :4].long(), out[:, :, 4:8], out[:, :, 8:12].long()
        return out[:, :, :4].long(), out[:, :, 4:8]


class StreamRank(FusedLowerRank):
    @staticmethod
    def forward(ctx, dots, prior, gate, thr, ids, fixed):
        if fixed is None:
            return FusedLowerRank.forward(ctx, dots, prior, gate, thr, ids, True)
        else:
            chosen, conf = LowerRank.forward(
                ctx, dots, prior, gate, thr, ids, False, fixed
            )
        return chosen, conf, fixed

    @staticmethod
    def backward(ctx, _, dc, _slots):
        return (*Rank.backward(ctx, None, dc), None)


class ActiveMatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, i):
        if (
            i.shape not in ((1, 8192, 64), (1, 32768, 64))
            or t.shape != (len(t), 240)
            or len(t) < 2 * i.size(1)
            or t.dtype != torch.float32
            or i.dtype != torch.float32
        ):
            raise ValueError("expected a U4 table and 64 FP32 slots")
        n = i.size(1)
        y = t.new_empty((1, n, 4, 64))
        launch("match_slots", (t, i, y), n, len(t) - n)
        ctx.save_for_backward(t, i)
        return y

    @staticmethod
    def backward(ctx, g):
        t, i = ctx.saved_tensors
        dx = torch.zeros_like(t)
        launch("match_deriv", (t, i, dx, g.contiguous()), i.size(1), len(t) - i.size(1))
        return dx, None


class Prior(torch.autograd.Function):
    """Reduce the long weight gradient as 64 independent partial products."""

    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(x, w)
        return F.linear(x, w, b)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        pieces = torch.bmm(
            g.reshape(64, 128, 3).transpose(1, 2), x.reshape(64, 128, 96)
        )
        return g @ w, pieces.sum(0), g.sum((0, 1))


def locate(layer, keys, history, ask, lower, q, *, tiled=False):
    # Exploration generates 112 or 160 slots by probing additional sign
    # buckets. Preserve every candidate and its ordinal. Pad only the last
    # similarity tile, then rank against the original, unpadded list.
    def match(tile):
        return (
            ActiveMatch.apply(table, tile) if tiled else Match.apply(table, tile, True)
        )

    probes = None
    if layer.explore and tiled:
        probes = (layer.explore, layer.probe)
    elif layer.explore:
        from train44 import candidates

        probes = candidates(layer, keys, history, ask, q)
    table, am, ids = Encode.apply(
        keys, history, ask, coeff(layer.lo, layer.hi), probes, tiled
    )
    layer.candidates = ids.long()
    prior = (Prior.apply if tiled else F.linear)(am, layer.query_gate, layer.mix_bias)
    if probes is not None:
        parts = []
        for chunk in ids.split(64, -1):
            n = chunk.size(-1)
            tile = F.pad(chunk, (0, 64 - n), value=-1).contiguous()
            parts.append(match(tile)[..., :n])
        dots = torch.cat(parts, -1)
        if tiled:
            return LowerRank.apply(dots, prior, layer.sim_gate, layer.threshold, ids)
        return _rank(
            dots,
            prior,
            layer.sim_gate,
            layer.threshold,
            ids,
            Gate.apply,
        )[:2]
    dots = match(ids)
    args = (dots, prior, layer.sim_gate, layer.threshold, ids)
    if lower and tiled:
        return FusedLowerRank.apply(*args)
    return (LowerRank if lower else Rank).apply(*args)
