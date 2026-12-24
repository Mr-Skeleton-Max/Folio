"""Block48 plus one continuous residual before the upper Ledger layer."""

import torch
import torch_npu
from torch import nn
from torch.nn import functional as F
from stack import norm, linear
from model42 import Model, enable


class Lower(Model):
    # Keep the U4 residual and remote value in hidden space at every position.
    def combine(self, x, y, cold):
        layer = self.net.layers[-1]
        z = x + linear(y.view_as(x), layer.out)
        f = torch_npu.npu_swiglu(linear(norm(z, layer.ffn), layer.gate), dim=-1)
        raw_residual = z + linear(f, layer.down)
        z = norm(raw_residual, self.net.final)
        return (
            z.float() + F.pad(cold * self.gain / 0.16, (0, 192))
        ).bfloat16(), raw_residual


class ResidualStack(nn.Module):
    def __init__(self, tag, seed=3501):
        super().__init__()
        assert tag in ("identity", "detached")
        self.lower = Lower("u4", seed)
        self.upper = Model("u4", seed + 1)
        self.upper.net.embed = self.lower.net.embed
        self.tag = tag
        self.explore = 0
        self.drop_lower = False
        self.drop_upper = False

    def activate(self, config="route"):
        enable(self.lower, config)
        enable(self.upper, config)
        return self

    def forward(self, raw, qcpu):
        a, b = self.lower, self.upper
        # Invalidate the vocabulary projection between evaluation panels.
        if not self.training and self._projection_key is None:
            b._projection_key = None
            self._projection_key = True
        a.explore = b.explore = self.explore
        dev = a.unit.device
        x = raw.to(dev)
        allq = torch.arange(x.shape[1], device=dev)
        q = qcpu.to(dev)
        h, k, hist = a.features(x)
        history, ask, _ = a.align(h, hist, a.memory)
        ids, conf = a.locate35(k, history, ask, allq)
        self.lower_ids = ids
        # Same routing, parameter shapes, and execution budget for the depth control.
        bridge, skip = a.read(
            a.bank33(h, x, allq), ids, conf, "hot" if self.drop_lower else "joint"
        )
        if self.tag == "detached":
            skip = skip.detach()
        h, k, hist = upper_features(b, x, bridge, skip)
        history, ask, _ = b.align(h, hist, b.memory)
        chosen, conf = b.locate35(k, history, ask.index_select(1, q), q)
        self.candidates = b.candidates
        z = b.read(
            b.bank33(h, x, q), chosen, conf, "hot" if self.drop_upper else "joint"
        )
        return z, chosen, {}

    _projection_key = None


def upper_features(self, raw, bridge, skip):
    # Adapt fast35.features. Retain the lexical address branch from the shared
    # embedding. Feed the preceding block to the state scan, Ledger and reader.
    import copy
    import math
    from fast35 import window, base_layout

    b, t = raw.shape
    dev = raw.device
    x = self.net.embed(raw).bfloat16()
    r = F.pad(linear(norm(x, self.unit), self.reduce), (0, 0, 7, 0))
    phrase = window(r, 8).flatten(2)
    local = (
        self.local_keys(phrase)
        if hasattr(self, "local_keys")
        else F.normalize(linear(phrase, self.first).float(), dim=-1)
    )
    r = F.pad(linear(norm(bridge, self.unit), self.reduce), (0, 0, 7, 0))
    phrase = window(r, 8).flatten(2)
    hist = F.normalize(
        linear(F.pad(phrase[:, :, :224], (0, 32)), self.write).float(), dim=-1
    )
    first = self.net.layers[0]
    # Sorting the positions in occurrence order gives both scan segments and Ledger expiry.
    keys = raw + 32000 * torch.arange(b, device=dev)[:, None]
    # Unique composite integer keys avoid stable-sort CPU fallback. Bitcast a
    # positive normal FP32 interval to keep all position bits during device sort.
    assert 32000 * b * t < 2**30
    unique = keys.int() * t + torch.arange(t, device=dev, dtype=torch.int32)
    order = (unique.flatten() + 536870912).view(torch.float32).argsort()
    sorted_tokens = keys.flatten().index_select(0, order)
    undo = order.float().argsort()
    first.grouped = (sorted_tokens, order, undo)
    self.memory = first(raw, hist)
    z = (
        bridge * 0.01
        + linear(phrase, self.mix) * 0.04
        + linear(self.memory.bfloat16(), first.read) * 0.25
    )
    z = z + skip
    nxt = torch.cat(
        [
            torch.where(
                sorted_tokens[1:] == sorted_tokens[:-1],
                order[1:],
                torch.full_like(order[1:], b * t),
            ),
            torch.full_like(order[:1], b * t),
        ]
    )
    nxt = (
        nxt.index_select(0, undo).view(b, t) - torch.arange(b, device=dev)[:, None] * t
    )
    ids = torch.arange(t, device=dev)
    end = torch.maximum(nxt, ids + 64).clamp_max(t - 1)
    base, qmul = base_layout(b, t, dev)
    layout = copy.copy(base)
    layout.mask = (base.mask.view(b, t, t) | (end[:, None, :] < ids[:, None])).view_as(
        base.mask
    )
    if t > 2048:
        at = ids[::64, None]
        count = ((end[:, None] >= at) & (ids < at + 64)).float().sum(-1)
        scale = (
            (count.log() / math.log(2048))
            .clamp_min(1)[:, :, None]
            .expand(-1, -1, 64)
            .reshape(b, t, 1)
        )
        layout.scale = scale.bfloat16().unsqueeze(-1)
        layout.left = (qmul[None] * scale).bfloat16().unsqueeze(-1)
    return self.net.layers[1](z, layout), local, hist
