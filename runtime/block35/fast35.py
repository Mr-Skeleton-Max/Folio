"""Training-only device implementations. Same weights, same four-page causal graph."""

from functools import lru_cache
from types import MethodType
import math
import torch
from torch.nn import functional as F
from stack import norm, linear, static_layout
from network import select
import regions as reg


@lru_cache(16)
def positions(dev, t, w):
    return (
        torch.arange(t, device=dev)[:, None] + torch.arange(w, device=dev)
    ).flatten()


def window(x, w):
    b, n, c = x.shape
    t = n + 1 - w
    return x.index_select(1, positions(x.device, t, w)).view(b, t, w, c)


def encode(net, local, state):
    # Sign projection, with identical little-endian packing and modular arithmetic.
    ch = torch.cat(
        (
            local[..., :32],
            local[..., 32:48] + 0.125 * state[..., 32:48],
            state[..., 48:64],
        ),
        -1,
    )
    signs = (ch.reshape(*ch.shape[:2], 4, 16) >= 0).float()
    rest = (signs * net.bits).sum(-1)
    # Split the modular dot product to keep all reductions exactly representable.
    quant = (local * 256).round().clamp(-127, 127)
    lo = (quant * net.lo).sum(-1)
    hi = (quant * net.hi).sum(-1).remainder(768)
    first = (lo + 256 * hi).remainder(196608)
    return torch.cat((first[..., None], rest[..., 1:]), -1), ch[..., 16:].reshape(
        *ch.shape[:2], 3, 16
    )


def mask_candidates(net, k, history, ask, q):
    b, t, _ = k.shape
    if hasattr(net, "addresses"):
        wr, rd, ch = net.addresses(k, history, ask, q)
    else:
        wr, _ = encode(net, k, history)
        rd, ch = encode(net, k.index_select(1, q), ask)
    # Each mask row may select only the last 16 matching predecessors in its table.
    probes = [rd]
    if net.training and net.explore:
        # All ambiguous sign bits explored in a fixed number of masked passes.
        ix = ch.abs().argsort(-1)[..., : net.explore]
        flips = net.probe.index_select(0, ix.flatten()).view_as(ix) * (
            1 - 2 * (ch.gather(-1, ix) >= 0).float()
        )
        for u in range(net.explore):
            flipped = flips[..., u]
            if flipped.shape[-1] == 1:
                flipped = F.pad(flipped, (2, 0))
            probes.append(rd[..., 1:] + flipped)
    if getattr(net, "fuse_route", False) and t <= 8192 and t % 256 == 0:
        from fusion35 import bucket_top16

        ids = bucket_top16(wr, rd if len(probes) == 1 else torch.cat(probes, -1), q)
    else:
        pos = torch.arange(t, device=k.device, dtype=torch.float32)
        valid = pos[None, :] < q.float()[:, None] - 65

        def candidates(w, r):
            visible = (w == r[..., None]) & valid[None, :, None, :]
            return torch.where(visible, pos, -1.0).topk(16, -1).values.flatten(2)

        wr = wr.transpose(1, 2)[:, None]
        ids = torch.cat(
            [
                candidates(wr if i == 0 else wr[:, :, 1:], r)
                for i, r in enumerate(probes)
            ],
            -1,
        )
    ordered = ids.sort(-1, descending=True).values
    return torch.cat(
        [
            ordered[..., :1],
            ordered[..., 1:].masked_fill(ordered[..., 1:] == ordered[..., :-1], -1),
        ],
        -1,
    ).long()


@torch.no_grad()
def pick(ids, score):
    # Candidates are descending by position. max breaks score ties by recency.
    pages = (ids + 1) // 4
    valid = ids >= 0
    slots = []
    for _ in range(4):
        val, ix = score.masked_fill(~valid, -1e4).max(-1, keepdim=True)
        slots.append(ix.masked_fill(val < -9000, -1))
        valid = valid & (pages != pages.gather(-1, ix))
    return torch.cat(slots, -1)


def device_route(self, k, history, ask, q):
    with torch.no_grad():
        ids = mask_candidates(self, k, history, ask, q)
    safe = ids.clamp_min(0)
    key = self.quant(k)
    loc = (select(key, safe) * key.index_select(1, q)[:, :, None]).sum(-1)
    sim = (select(self.quant(history), safe) * self.quant(ask)[:, :, None]).sum(-1)
    slots = pick(ids, 4 * loc.detach() + sim.detach())
    self.candidates = ids
    logits = (48 * loc + F.softplus(18 * (sim - self.threshold))).masked_fill(
        ids < 0, -1e4
    )
    idx = slots.clamp_min(0)
    chosen = ids.gather(-1, idx).masked_fill(slots < 0, -1)
    conf = logits.log_softmax(-1).gather(-1, idx) + 24 * (loc.gather(-1, idx) - 1)
    return chosen, conf


def forward(self, raw, qcpu):
    dev = self.unit.device
    q = qcpu.to(dev)
    x = raw.to(dev)
    h, k, hist = self.features(x if self.all_device else raw)
    history, ask, _ = self.align(h, hist, self.memory)
    chosen, conf = self.locate35(k, history, ask.index_select(1, q), q)
    return self.read(self.bank33(h, x, q), chosen, conf, "joint"), chosen, {}


def enable(net, config):
    dev = net.unit.device
    if config == "window":
        net.device_windows = True
        return
    net.device_windows = True
    net.fuse_route = config == "route"
    net.all_device = config in ("all", "fused", "both", "route")
    if config in ("fused", "both", "route"):
        from fusion35 import fused_align

        net.align = MethodType(fused_align, net)
    coef = torch.as_tensor(reg._COEFF)
    net.lo = (coef % 256).float().to(dev)
    net.hi = (coef // 256).float().to(dev)
    net.probe = (2 ** torch.arange(16)).float().to(dev)
    net.bits = (2 ** torch.arange(16))[None, :] * (
        torch.arange(16)[None, :] < torch.tensor([16, 15, 14, 14])[:, None]
    )
    net.bits = net.bits.float().to(dev)
    net.locate35 = MethodType(device_route, net)
    net.forward = MethodType(forward, net)
    if net.all_device:
        net.features = MethodType(features, net)
        net.net.layers[0].forward = MethodType(scan, net.net.layers[0])
        if config in ("both", "route"):
            from fusion35 import fused_scan

            net.net.layers[0].forward = MethodType(fused_scan, net.net.layers[0])


def shifted(x, j):
    return torch.cat([torch.zeros_like(x[:j]), x[:-j]], 0)


def scan(self, raw, history):
    """Per-symbol parallel scan, static launch count, no data-dependent host scalar."""
    ordered, order, undo = self.grouped
    x = history.flatten(0, 1).index_select(0, order)
    valid = []
    for i in range((raw.shape[1] - 1).bit_length()):
        j = 1 << i
        ok = torch.cat(
            [
                torch.zeros_like(ordered[:j], dtype=torch.bool),
                ordered[j:] == ordered[:-j],
            ]
        )
        valid.append((j, ok[:, None, None]))
    rate = self.rate()
    a = 1 - rate
    end = rate * x[:, None]
    for j, ok in valid:
        end = end + a * shifted(end, j) * ok
        a = a * a
    m = shifted(end, 1) * valid[0][1]
    w = self.write(x, m)
    trace = w * x[:, None]
    a = 1 - w
    for j, ok in valid:
        trace = trace + a * shifted(trace, j) * ok
        a = a * shifted(a, j)
    before = shifted(trace, 1) * valid[0][1]
    return F.normalize(
        before[:, 0].index_select(0, undo).view_as(history), dim=-1, eps=1e-5
    )


@lru_cache(8)
def base_layout(b, t, dev):
    u = 256 if t <= 2048 else 512
    # Cache positional constants once per training shape. All live masks depend on device tensors.
    from horizon import pos

    layout = static_layout("F", b, t, 64, u, False, 4, 64, dev)
    return layout, pos(t, 4, 64, u)[3].to(dev)


def features(self, raw):
    import copy

    b, t = raw.shape
    dev = raw.device
    x = self.net.embed(raw).bfloat16()
    r = F.pad(linear(norm(x, self.unit), self.reduce), (0, 0, 7, 0))
    phrase = window(r, 8).flatten(2)
    local = (self.local_keys(phrase) if hasattr(self, "local_keys")
             else F.normalize(linear(phrase, self.first).float(), dim=-1))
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
        x
        + linear(phrase, self.mix) * 0.04
        + linear(self.memory.bfloat16(), first.read) * 0.25
    )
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
