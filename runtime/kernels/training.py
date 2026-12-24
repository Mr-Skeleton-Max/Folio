"""Reusable geometry for resident Folio training. No state survives between batches."""

import math

import torch
from torch.nn import functional as F


class Tiles:
    """One batched SDPA for all query tiles. All indices are absolute token offsets."""

    def __init__(self, rows, keys, visible, scale=None):
        self.keys = keys.flatten()
        self.mask = visible[:, None]
        self.groups, self.width, self.count = visible.shape
        tau = 2.0 ** torch.arange(6, 10, device=rows.device).float()
        origin = rows[:, -1:]
        self.left = torch.exp2((origin - rows)[..., None] / tau)
        self.right = torch.exp2((keys - origin)[..., None] / tau)
        self.scale = scale

    def __call__(self, q, k, v):
        def gather(z):
            return z.index_select(0, self.keys).view(self.groups, self.count, 4, 64)

        a, p = q.view(self.groups, self.width, 4, 64).chunk(2, -1)
        b, r = gather(k).chunk(2, -1)
        query = torch.cat([a, p * self.left[..., None].to(p.dtype)], -1)
        if self.scale is not None:
            query = query * self.scale.reshape(self.groups, self.width, 1, 1).to(
                q.dtype
            )
        key = torch.cat([b, r * self.right[..., None].to(r.dtype)], -1)
        y = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            gather(v).transpose(1, 2),
            attn_mask=self.mask,
        )
        return y.transpose(1, 2).reshape_as(q)


def layout(ids, capacity=0):
    n = len(ids)
    pos = torch.arange(n, device=ids.device)
    order = (ids * n + pos).argsort()
    tokens = ids[order]
    undo = order.argsort()
    next_pos = torch.where(tokens[:-1] == tokens[1:], order[1:], n)
    end = torch.maximum(pos + 64, F.pad(next_pos, (0, 1), value=n)[undo])
    # Compact only after taking the union of all rows in each tile. A key
    # remains visible through the query that replaces it, including that query.
    width = 256 if n % 256 == 0 else 64
    rows = pos.view(-1, width)
    live = (pos[None] <= rows[:, -1:]) & (end[None] >= rows[:, :1])
    longest = int(live.sum(1).max())
    count = min(n, max(capacity, ((longest + 63) // 64) * 64))
    keys = torch.where(live, pos, n).sort(dim=1).values[:, :count]
    safe = keys.masked_fill(keys == n, 0)
    visible = (keys[:, None] <= rows[:, :, None]) & (
        end[safe][:, None] >= rows[:, :, None]
    )
    scale = None
    if n > 2048:
        start = pos[::64, None]
        size = ((pos[None] < start) & (end[None] >= start)).sum(1) + 64
        scale = (size.float().log() / math.log(2048)).clamp_min(1).repeat_interleave(64)
    ledger = Tiles(rows, safe, visible, scale)
    rows = pos.view(-1, 64)
    keys = rows[:, :1] + torch.arange(-64, 64, device=ids.device)
    delta = rows[:, :, None] - keys[:, None]
    window = Tiles(
        rows, keys.clamp_min(0), (keys[:, None] >= 0) & (delta >= 0) & (delta <= 64)
    )
    return {
        "ledger_tiles": ledger,
        "window_tiles": window,
        "group": (tokens, order, undo),
    }
