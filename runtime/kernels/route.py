"""Look up the last 48 local and 16 state records with no dense query-by-key tensor."""

from functools import lru_cache

import regions
import torch
from torch.nn import functional as F

from .matching import Match


@lru_cache(maxsize=8)
def constants(device):
    coeff = torch.as_tensor(regions._COEFF, device=device)
    powers = torch.arange(14, device=device).float().exp2()
    return (coeff % 256).float(), (coeff // 256).float(), powers


def bucket_ids(key, history, ask, q):
    # Three round-robin pages of 16 have exactly the last 48 anchors as their union.
    lo, hi, powers = constants(key.device)
    quant = (key[..., -96:] * 256).round().clamp(-127, 127)
    # Split the modular sum to keep every intermediate exact in FP32 on Metal.
    low = (quant * lo).sum(-1)
    high = (quant * hi).sum(-1) % 320
    local = ((low + 256 * high) % 81920).int()

    def state(a):
        return ((a[..., 48:62] >= 0).float() * powers).sum(-1).int()

    return local, local.index_select(1, q), state(history), state(ask)


def latest(writes, reads, q, limit):
    # Strictly earlier than q - 65. Timesteps are unique inside a bucket.
    _, t = writes.shape
    dtype = torch.int32 if t <= 16384 else torch.long
    ticks = torch.arange(t, device=q.device, dtype=dtype)
    keys = (writes.to(dtype) * t + ticks).sort(-1).values
    boundary = reads.to(dtype) * t + (q - 65).clamp_min(0).to(dtype)
    stop = torch.searchsorted(keys, boundary.contiguous())
    rank = stop[..., None] - torch.arange(1, limit + 1, device=q.device)
    values = keys.gather(1, rank.clamp_min(0).flatten(1)).view_as(rank)
    return torch.where(
        (rank >= 0) & (values // t == reads[..., None]), values % t, -1
    ).long()


@torch.no_grad()
def candidates(key, history, ask, q):
    w, r, h, a = bucket_ids(key, history, ask, q)
    rows = torch.cat([latest(w, r, q, 48), latest(h, a, q, 16)], -1)
    ordered = rows.sort(-1, descending=True).values
    return torch.cat(
        (
            ordered[..., :1],
            ordered[..., 1:].masked_fill(ordered[..., 1:] == ordered[..., :-1], -1),
        ),
        -1,
    )


def route(model, key, history, ask, q, native):
    ask = ask.index_select(1, q)
    ids = candidates(key, history, ask, q)
    if not native or key.device.type == "cpu":
        return model.score_candidates(key, history, ask, q, ids)
    short = (
        F.normalize(key[..., :288].unflatten(-1, (3, 96))[..., 1:, -24:], dim=-1) * 0.5
    )
    local = torch.cat((key[..., :96], short.flatten(-2)), -1)
    bank = model.quant(torch.cat((local, history), -1))
    query = model.quant(torch.cat((local.index_select(1, q), ask), -1))
    dots = Match.apply(bank[0], query[0], ids[0].int().contiguous())[None]
    sims = torch.cat((dots[..., :1], 4 * dots[..., 1:3]), -1)
    return model.rank_candidates(ids, dots[..., 3], sims, ask)
