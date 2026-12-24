"""Two complete U4 blocks sharing the original embedding, weights and routing loss."""

import math
from pathlib import Path

import fast35
import torch
from residual51 import ResidualStack
from stack import linear, norm, swiglu
from torch.nn import functional as F

from .loss import criterion
from .reader import read
from .route import route
from .scan import state as scan_state
from .training import layout


def project(layer, x, t):
    q, k, v = linear(norm(x, layer.attn), layer.qkv).view(-1, 3, 4, 64).unbind(1)
    theta = torch.arange(t, t + len(x), device=x.device, dtype=torch.float32)[
        :, None
    ] / (100000.0 ** (torch.arange(0, 32, 2, device=x.device).float() / 32))
    c, s = theta.cos()[:, None].to(x.dtype), theta.sin()[:, None].to(x.dtype)

    def rotate(a):
        z, u, v = a.split((32, 16, 16), -1)
        return torch.cat((z, u * c - v * s, v * c + u * s), -1)

    return rotate(norm(q, layer.q)), rotate(norm(k, layer.k)), v


def residual(layer, x, y):
    h = x + linear(y.reshape_as(x).to(x.dtype), layer.out)
    return h + linear(swiglu(linear(norm(h, layer.ffn), layer.gate)), layer.down)


def ledger(layer, x, ids, t, state):
    """Retain the most recent instance of each token plus the trailing window."""
    q, k, v = project(layer, x, t)
    if "ledger_tiles" in state:
        return residual(layer, x, state["ledger_tiles"](q, k, v))
    at = torch.arange(t, t + len(x), device=x.device)
    times = at
    if "ledger" in state:
        prev, when, pk, pv = state["ledger"]
        ids, times, k, v = [
            torch.cat((a, b)) for a, b in zip((prev, when, pk, pv), (ids, at, k, v))
        ]
    order = (ids * (len(ids) + 1) + torch.arange(len(ids), device=x.device)).argsort()
    tokens, positions = ids[order], times[order]
    # The replacement itself may still attend to the row being replaced.
    expiry = torch.where(tokens[:-1] == tokens[1:], positions[1:], 2**30)
    end = torch.maximum(times + 64, F.pad(expiry, (0, 1), value=2**30)[order.argsort()])
    if "stream" in state:
        keep = end >= t + len(x)
        state["ledger"] = tuple(a[keep] for a in (ids, times, k, v))
    tau = torch.tensor([64, 128, 256, 512], device=x.device)
    # Factor the positional decay around each tile's last query. This avoids
    # both a full score matrix and large absolute-position exponents.
    parts = []
    for i in range(0, len(x), 256):
        rows = at[i : i + 256]
        origin = rows[-1]
        count = i + len(rows) + len(k) - len(x)
        ts, ends = times[:count], end[:count]
        visible = (ts <= rows[:, None]) & (ends >= rows[:, None])
        bases = rows // 64 * 64
        scale = torch.ones(len(rows), device=x.device)
        if t + len(x) > 2048:
            # Past the first block, preserve the 64-query scale across step calls.
            starts = (
                torch.arange(
                    (t + i) // 64, (t + i + len(rows) - 1) // 64 + 1, device=x.device
                )
                * 64
            )
            live = ((ts < starts[:, None]) & (ends >= starts[:, None])).sum(-1)
            levels = ((live.float() + 64).log() / math.log(2048)).clamp_min(1)
            if (t + i) % 64:
                levels[0] = state["scale"]
            state["scale"] = levels[-1].clone()
            scale = levels[bases // 64 - (t + i) // 64]
        else:
            state["scale"] = scale[-1].clone()
        a, p = q[i : i + len(rows)].chunk(2, -1)
        b, r = k[:count].chunk(2, -1)
        left = torch.exp2((origin - rows[:, None]) / tau).to(x.dtype)
        right = torch.exp2((ts[:, None] - origin) / tau).to(x.dtype)
        qq = torch.cat([a, p * left[..., None]], -1) * scale[:, None, None].to(x.dtype)
        kk = torch.cat([b, r * right[..., None]], -1)
        y = F.scaled_dot_product_attention(
            qq.transpose(0, 1)[None],
            kk.transpose(0, 1)[None],
            v[:count].transpose(0, 1)[None],
            attn_mask=visible,
        )
        parts.append(y[0].transpose(0, 1))
    return residual(layer, x, torch.cat(parts))


def shallow(m, ids, t, state, bridge, dtype):
    x = m.net.embed(ids).to(dtype)

    def phrase(z, name):
        r = linear(norm(z, m.unit), m.reduce)
        buf = torch.cat((state[name], r)) if name in state else F.pad(r, (0, 0, 7, 0))
        if "stream" in state:
            state[name] = buf[-7:].clone()
        return (
            buf.unfold(0, 8, 1).transpose(-1, -2).reshape(1, len(ids), 256).contiguous()
        )

    lexical = phrase(x, "lexical")
    key = m.local_keys(lexical)
    taps = lexical if bridge is None else phrase(bridge[0], "context")
    hist = F.normalize(
        linear(F.pad(taps[:, :, :224], (0, 32)), m.write).float(), dim=-1
    )
    first = m.net.layers[0]
    if "stream" in state:
        if "carry" not in state:
            state["carry"] = [hist.new_zeros((32000, n, 96)) for n in (4, 1)]
        mem = first(ids[None].cpu(), hist, state["carry"]).reshape_as(hist)
    elif "group" in state and x.device.type in ("cuda", "mps"):
        mem = scan_state(first, state["group"], hist)
    else:
        order = (ids * len(ids) + torch.arange(len(ids), device=ids.device)).argsort()
        first.grouped = (ids[order], order, order.argsort())
        mem = (
            fast35.scan(first, ids[None], hist)
            if len(ids) > 1
            else torch.zeros_like(hist)
        )
        del first.grouped
    start = x if bridge is None else bridge[0] * 0.01
    z = (
        start
        + linear(taps[0], m.mix) * 0.04
        + linear(mem[0].to(dtype), first.read) * 0.25
    )
    if bridge is not None:
        z = z + bridge[1]
    h = ledger(m.net.layers[1], z, ids, t, state)
    history, ask, tail = m.align(h[None], hist, mem, state.get("trail"))
    if "stream" in state:
        state["trail"] = tail
    return h, key, history, ask


def bank(state, name, k, v):
    if name in state:
        old_k, old_v = state[name]
        k, v = torch.cat((old_k, k)), torch.cat((old_v, v))
    if "stream" in state:
        state[name] = k[-64:].clone(), v[-64:].clone()
    return k, v


def windows(m, h, t, state, native):
    if "window_tiles" in state:
        for layer in m.net.layers[2:5]:
            h = residual(layer, h, state["window_tiles"](*project(layer, h, t)))
        return h
    dist = -m.near.expand(len(h), 65)
    loc = torch.arange(len(h), device=h.device)[:, None] + min(t, 64) - dist
    bias = h.new_zeros((len(h), 65, 4), dtype=torch.float32)
    for i in range(2, 5):
        layer = m.net.layers[i]
        q, k, v = project(layer, h, t)
        k, v = bank(state, i, k, v)
        y, _ = read(q, k, v, loc, dist, bias, native)
        h = residual(layer, h, y)
    return h


def finish(m, h, q, k, v, query, chosen, conf, t, native, remote=None):
    # Absolute locations set decay. Physical offsets address only available rows.
    rows = query + t
    loc = m.positions(rows, chosen, "joint")[0]
    dist = (rows[:, None] - loc).clamp_min(0)
    bias = F.pad(m.prior(chosen, conf)[0], (0, 0, 65, 0))
    if remote is not None:
        offsets = torch.arange(len(query) * 16, device=h.device).reshape(-1, 16) + len(
            k
        )
        physical = torch.cat((loc[:, :65] - max(0, t - 64), offsets), 1)
        loc = physical.masked_fill(loc < 0, -1)
        rk, rv = remote.reshape(-1, 2, 4, 64).unbind(1)
        k, v = torch.cat((k, rk)), torch.cat((v, rv))
    y, cold = read(q[query], k, v, loc, dist, bias, native)
    skip = residual(m.net.layers[-1], h[query], y)
    z = norm(skip, m.net.final).float() + F.pad(cold * m.gain / 0.16, (0, 192))
    return z.to(h.dtype), skip


def block(m, ids, query, bridge, dtype, native, t=0, state=None):
    state = {} if state is None else state
    h, key, hist, ask = shallow(m, ids, t, state, bridge, dtype)
    disk = state.get("stream")
    if disk is None:
        chosen, conf = route(m, key, hist, ask, query, native)
    else:
        request = disk.submit(t, key, hist, ask, query)
    h = windows(m, h, t, state, native)
    q, k, v = project(m.net.layers[-1], h, t)
    tied = F.normalize(m.net.embed(ids)[:, :64].float(), dim=-1)
    v = torch.cat((tied[:, None].to(dtype), v[:, 1:]), 1)
    remote = None
    if disk is not None:
        chosen, conf, remote = disk.complete(request, k, v)
        k, v = bank(state, "hot", k, v)
        if not len(query):
            return None, chosen
    return finish(m, h, q, k, v, query, chosen, conf, t, native, remote), chosen


class Folio(ResidualStack):
    """Drop-in checkpoint names. Forward expects IDs [batch,time] and query indices [n]."""

    def __init__(self, native=True, dtype=torch.bfloat16):
        super().__init__("identity")
        self.native, self.compute_dtype = native, dtype
        self.fast_train = native

    def projection(self):
        w = self.lower.net.embed.weight
        return torch.cat((0.16 * F.normalize(w[:, :64], dim=-1), w[:, 64:]), -1).to(
            self.compute_dtype
        )

    def _sequence(self, ids, query, geometry=None):
        if (
            geometry is None
            and self.training
            and self.fast_train
            and ids.device.type in ("cuda", "mps")
            and len(ids) % 64 == 0
            and len(ids) <= 8192
        ):
            geometry = layout(ids)
        bridge, lo = block(
            self.lower,
            ids,
            torch.arange(len(ids), device=ids.device),
            None,
            self.compute_dtype,
            self.native,
            state=geometry,
        )
        (z, _), hi = block(
            self.upper,
            ids,
            query,
            bridge,
            self.compute_dtype,
            self.native,
            state=geometry,
        )
        return z, lo[0], hi[0]

    def loss(self, raw, query, targets, geometry=None):
        """Dense labels only. Pass one training sequence and all supervised query positions."""
        if raw.ndim != 2 or len(raw) != 1:
            raise ValueError("loss expects a single sequence [1,T]")
        z, _, _ = self._sequence(raw[0], query, geometry)
        return criterion(F.linear(z, self.projection()), targets)

    def forward(self, raw, qcpu):
        dev = self.lower.unit.device
        query = qcpu.to(dev, dtype=torch.long)
        vocab = self.projection()
        results = []
        for ids in raw.to(dev, dtype=torch.long):
            z, lo, hi = self._sequence(ids, query)
            results.append((F.linear(z, vocab).float(), lo, hi))
        logits, self.lower_ids, chosen = [torch.stack(group) for group in zip(*results)]
        return logits, chosen, {}


def load(path, device, native=True, dtype=torch.bfloat16):
    net = Folio(native, dtype)
    weights = torch.load(Path(path), map_location="cpu", weights_only=True)
    net.load_state_dict(weights, strict=True)
    return net.to(device).eval()
