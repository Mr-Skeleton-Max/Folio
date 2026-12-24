"""One long-term slot per KV head and token type. Current writes take effect after reading."""

from unittest.mock import patch

import torch


def rotating_ends(ids, window=64):
    b, t = ids.shape
    tok, order = ids.sort(stable=True, dim=1)
    col = torch.arange(t)[None].expand(b, t)
    new = torch.ones_like(tok, dtype=torch.bool)
    new[:, 1:] = tok[:, 1:] != tok[:, :-1]
    rank = col - torch.where(new, col, 0).cummax(1).values
    next2 = torch.full_like(order, t - 1)
    next2[:, :-2] = torch.where(tok[:, :-2] == tok[:, 2:], order[:, 2:], t - 1)
    next1 = torch.full_like(order, t - 1)
    next1[:, :-1] = torch.where(tok[:, :-1] == tok[:, 1:], order[:, 1:], t - 1)
    result = []
    for g in (0, 1):
        # Both groups write the first occurrence. Later writes alternate 0,1,0,1...
        write = new | ((rank - 1) % 2 == g)
        expiry = torch.where(write, next2, order)
        if g == 0:
            expiry = torch.where(new, next1, expiry)
        ends = torch.maximum(expiry, (order + window).clamp_max(t - 1))
        result.append(torch.empty_like(order).scatter_(1, order, ends))
    return result


class Heads:
    def __init__(self, raw, device, rotate):
        import horizon

        ends = rotating_ends(raw) if rotate else [horizon.expiry(raw, 64)] * 2
        self.groups = []
        for i, end in enumerate(ends):
            with patch.object(horizon, "expiry", lambda ids, w, e=end: e):
                pack = horizon.plan(raw, "L", 64, 512)
            group = horizon.Layout(pack, 4, 64, device)
            # Keep the original head-specific split-horizon constants.
            group.h = 2
            group.left = group.left[:, :, 2 * i : 2 * i + 2].contiguous()
            group.right = group.right[:, :, 2 * i : 2 * i + 2].contiguous()
            self.groups.append(group)

    def apply(self, q, k, v):
        return torch.cat(
            [
                g.apply(*[x[:, :, i * 2 : i * 2 + 2].contiguous() for x in (q, k, v)])
                for i, g in enumerate(self.groups)
            ],
            dim=2,
        )
