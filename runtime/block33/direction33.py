"""One matrix per active symbol. Causal segmented scans in training, online updates in decoding."""

import torch
from torch import nn
from torch.nn import functional as F
from stack import norm, linear, prepare, transfer
from read33 import Carry, All


def group(raw, dev):
    ids = (raw + 32000 * torch.arange(len(raw))[:, None]).flatten()
    tokens, order = ids.sort(stable=True)
    starts = torch.ones_like(tokens, dtype=torch.bool)
    starts[1:] = tokens[1:] != tokens[:-1]
    n = torch.arange(len(order))
    rank = n - torch.where(starts, n, 0).cummax(0).values
    last = torch.cat((starts[1:], starts[:1])).nonzero().flatten()
    return [a.to(dev) for a in (tokens, order, order.argsort(), rank, last)], int(
        rank.max()
    )


def previous(x, j):
    return torch.cat((torch.zeros_like(x[:j]), x[:-j]), 0)


def scan(trans, add, rank, limit, initial=None):
    # Compose A_later A_earlier and A_later b_earlier + b_later at doubling distances.
    j = 1
    while j <= limit:
        valid = (rank >= j)[:, None, None]
        add = add + torch.bmm(trans, previous(add, j)) * valid
        trans = torch.where(valid, torch.bmm(trans, previous(trans, j)), trans)
        j *= 2
    inclusive = add if initial is None else add + torch.bmm(trans, initial)
    shifted = previous(inclusive, 1)
    before = torch.where(
        (rank > 0)[:, None, None], shifted, 0.0 if initial is None else initial
    )
    return before, inclusive


class Direction(nn.Module):
    def __init__(self):
        super().__init__()
        self.direction = nn.Linear(96, 4, bias=True)
        self.rate = nn.Linear(96, 1, bias=True)
        self.strength = nn.Linear(96, 1, bias=False)
        self.slope = nn.Parameter(torch.tensor(5.0))
        self.base = nn.Parameter(torch.tensor(-1.0))
        self.read = nn.Linear(96, 256, bias=False)
        self.intervene = ""

    def gates(self, v):
        k = F.normalize(self.direction(v), dim=-1, eps=1e-5)
        if self.intervene == "flat":
            k = torch.full_like(k, 0.5)
        return k, self.rate(v).sigmoid()

    def write(self, v, pred):
        sim = (pred * v).sum(-1, keepdim=True)
        if self.intervene == "blind":
            sim = torch.zeros_like(sim)
        return (self.base + self.slope * sim + self.strength(v)).sigmoid()

    def forward(self, raw, history, carry=None):
        if raw.numel() == 1 and carry is not None:
            index = raw.flatten().to(history.device)
            m, h = [s.index_select(0, index) for s in carry]
            v = history.view(1, 96)
            k, beta = self.gates(v)
            pred = torch.bmm(k[:, None], m)[:, 0]
            w = self.write(v, pred)
            carry[0].index_copy_(
                0, index, m + (k * beta)[:, :, None] * (v - pred)[:, None]
            )
            carry[1].index_copy_(0, index, h + w[:, None] * (v[:, None] - h))
            return F.normalize(h, dim=-1, eps=1e-5)
        (tokens, order, undo, rank, last), limit = group(raw, history.device)
        v = history.flatten(0, 1).index_select(0, order)
        k, beta = self.gates(v)
        matrix0 = trace0 = None
        if carry is not None:
            assert len(raw) == 1
            matrix0, trace0 = [s.index_select(0, tokens) for s in carry]
        eye = torch.eye(k.size(-1), device=v.device)[None]
        bk = (beta * k)[:, :, None]
        m, end = scan(eye - bk * k[:, None], bk * v[:, None], rank, limit, matrix0)
        pred = torch.bmm(k[:, None], m)[:, 0]
        w = self.write(v, pred)[:, None]
        if getattr(self, "capture", False):
            self.observed = w.flatten().index_select(0, undo).detach()
        trace, tail = scan(1.0 - w, w * v[:, None], rank, limit, trace0)
        if carry is not None:
            idx = tokens.index_select(0, last)
            carry[0].index_copy_(0, idx, end.index_select(0, last))
            carry[1].index_copy_(0, idx, tail.index_select(0, last))
        return F.normalize(
            trace[:, 0].index_select(0, undo).view_as(history), dim=-1, eps=1e-5
        )


class Directional(Carry):
    def __init__(self, seed, kind):
        assert kind == "L"
        super().__init__(seed, kind)
        torch.manual_seed(29500 + seed)
        self.net.layers[0] = Direction()

    def features(self, raw, pattern=None):
        x = self.net.embed(raw.npu()).bfloat16()
        xx = norm(x, self.unit)
        t = raw.size(1)
        r = F.pad(linear(xx, self.reduce), (0, 0, 7, 0))
        phrase = torch.cat([r[:, i : i + t] for i in range(8)], -1)
        local = F.normalize(linear(phrase, self.first).float(), dim=-1)
        hist = F.normalize(
            linear(F.pad(phrase[:, :, :224], (0, 32)), self.write).float(), dim=-1
        )
        first = self.net.layers[0]
        self.memory = first(raw, hist)
        z = (
            x
            + linear(phrase, self.mix) * 0.04
            + linear(self.memory.bfloat16(), first.read) * 0.25
        )
        layout = transfer(prepare(raw, "L", 64, 256 if t <= 2048 else 512), self.net)[
            "L"
        ]
        return self.net.layers[1](z, layout), local, hist

    def streaming(self, ids, history, state):
        return self.net.layers[0](ids[None], history, state)


class DirectionAll(Directional, All):
    """Use the same per-symbol router but attend to all causal positions."""
