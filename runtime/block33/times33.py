"""Four estimates of past context at different learned time scales per vocabulary entry.
The scalar write to the event trace depends on their agreement with each other and with
the current context. There is no supervision on statistics, gates, or event times.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from direction33 import group, previous, scan
from data25 import events


class Times(nn.Module):
    def __init__(self):
        super().__init__()
        self.rates = nn.Parameter(torch.tensor([-3.5, -1.8, 0.25, 4.0]))
        self.base = nn.Parameter(torch.tensor(-2.0))
        self.slope = nn.Parameter(torch.tensor(3.0))
        self.judge = nn.Sequential(nn.Linear(24, 48), nn.SiLU(), nn.Linear(48, 1))
        self.read = nn.Linear(96, 256, bias=False)
        self.intervene = ""

    def rate(self):
        rate = self.rates.sigmoid()
        if self.intervene == "flat":
            rate = rate.mean().expand_as(rate)
        return rate.view(1, 4, 1)

    def write(self, v, m, *, normalize=F.normalize):
        direction = normalize(m, dim=-1, eps=1e-5)
        context = (direction * v[:, None]).sum(-1)
        magnitude = (m * v[:, None]).sum(-1)
        cross = torch.bmm(direction, direction.transpose(1, 2)).flatten(1)
        inputs = torch.cat([context, magnitude, cross], -1)
        if self.intervene == "blind":
            inputs = torch.zeros_like(inputs)
        return (
            self.base
            + self.slope * inputs[:, :4].mean(-1, keepdim=True)
            + self.judge(inputs)
        ).sigmoid()[:, None]

    def forward(self, raw, history, carry=None):
        rate = self.rate()
        if raw.numel() == 1 and carry is not None:
            index = raw.flatten().to(history.device)
            m, h = [s.index_select(0, index) for s in carry]
            v = history.view(1, 96)
            w = self.write(v, m)
            carry[0].index_copy_(0, index, m + rate * (v[:, None] - m))
            carry[1].index_copy_(0, index, h + w * (v[:, None] - h))
            return F.normalize(h, dim=-1, eps=1e-5)
        (tokens, order, undo, rank, last), limit = group(raw, history.device)
        v = history.flatten(0, 1).index_select(0, order)
        matrix0 = trace0 = None
        if carry is not None:
            assert len(raw) == 1
            matrix0, trace0 = [s.index_select(0, tokens) for s in carry]
        # The diagonal recurrence is four independent scalar affine scans.
        a = (1 - rate).expand(len(v), 4, 1)
        end = rate * v[:, None]
        j = 1
        while j <= limit:
            valid = (rank >= j)[:, None, None]
            end = end + a * previous(end, j) * valid
            a = torch.where(valid, a * previous(a, j), a)
            j *= 2
        if matrix0 is not None:
            end = end + a * matrix0
        m = torch.where(
            (rank > 0)[:, None, None],
            previous(end, 1),
            0.0 if matrix0 is None else matrix0,
        )
        w = self.write(v, m)
        if getattr(self, "capture", False):
            self.observed = w.flatten().index_select(0, undo).detach()
        trace, tail = scan(1 - w, w * v[:, None], rank, limit, trace0)
        if carry is not None:
            idx = tokens.index_select(0, last)
            carry[0].index_copy_(0, idx, end.index_select(0, last))
            carry[1].index_copy_(0, idx, tail.index_select(0, last))
        return F.normalize(
            trace[:, 0].index_select(0, undo).view_as(history), dim=-1, eps=1e-5
        )


def curriculum(books, rng, t, b, step):
    from relay33 import overwrites

    if t <= 512 or rng.random() < 0.4:
        return overwrites(books, rng, t, b, step)
    # Randomize order and spacing independently of targets. No testing panel is reused.
    n = min(24, t // 192)
    gap = int(rng.integers(t // 4, t * 3 // 8))
    old = int(rng.choice([0, 0, 1, 2, 4]))
    count = int(rng.choice([0, 1, 2, 3, 4, 5]))
    width = n * 8
    reserve = old * (width + 8)
    x, q, p, other, u = events(books, rng, t, b, n, gap + reserve)
    start = t - width - gap - reserve - width
    x[:, start : start + reserve + width] = np.roll(
        x[:, start : start + reserve + width], reserve, axis=1
    )
    rows = np.arange(b)[:, None]
    # Choose the old alternative independently per example and per question.
    prior = np.where(
        rng.integers(2, size=p.shape) == 0, np.minimum(p, other), np.maximum(p, other)
    )

    def positions(offset):
        return offset + 8 * rng.random((b, n)).argsort(1)[:, :, None] + np.arange(8)

    for j in range(old):
        dest = positions(start + j * (width + 8) + int(rng.integers(9)))
        x[rows[:, :, None], dest] = x[
            rows[:, :, None], prior[:, :, None] - 15 + np.arange(8)
        ]
    anchors = x[:, q - 7]
    repeated = rng.random((b, n, 1)) < 0.5
    noise = rng.integers(3, 32000, (b, n, 7))
    for j in range(count):
        lo = gap * j // count
        hi = gap * (j + 1) // count
        dest = positions(t - width - gap + int(rng.integers(lo, hi - width + 1)))
        x[rows[:, :, None], dest[:, :, :7]] = np.where(
            repeated, noise, rng.integers(3, 32000, (b, n, 7))
        )
        x[rows, dest[:, :, 7]] = anchors
    return x, q, p
