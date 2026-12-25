"""Once per step, share the occurrence order and Ledger geometry across the residual pair."""

from types import MethodType
import math, copy
import torch
import torch.nn.functional as F
from stack import linear, norm
from fast35 import window, base_layout
import rotate44


def prepare(raw):
    b, t = raw.shape
    dev = raw.device
    # Sorting the positions in occurrence order gives both scan segments and Ledger expiry.
    keys = raw + 32000 * torch.arange(b, device=dev)[:, None]
    # Unique composite integer keys avoid stable-sort CPU fallback. Bitcast a
    # positive normal FP32 interval to keep all position bits during device sort.
    assert 32000 * b * t < 2**30
    unique = keys.int() * t + torch.arange(t, device=dev, dtype=torch.int32)
    order = (unique.flatten() + 536870912).view(torch.float32).argsort()
    sorted_tokens = keys.flatten().index_select(0, order)
    undo = order.float().argsort()
    group = (sorted_tokens, order, undo)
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
    layout.mask = (
        base.mask.view(b, t, t) | (end.int()[:, None, :] < ids.int()[:, None])
    ).view_as(base.mask)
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
    return layout, group


def features(self, raw, layout, group, bridge=None, skip=None):
    x = self.net.embed(raw).bfloat16()
    z, key, hist = inputs(self, raw, group, x, bridge, skip)
    return self.net.layers[1](z, layout), key, hist


def inputs(
    self,
    raw,
    group,
    x,
    bridge,
    skip,
    *,
    normalize=F.normalize,
    window_fn=window,
    state_fn=None,
    project_taps=None,
):
    def taps(z):
        if project_taps is not None:
            return project_taps(z, self.unit, self.reduce.weight)
        return window_fn(
            F.pad(linear(norm(z, self.unit), self.reduce), (0, 0, 7, 0)), 8
        ).flatten(2)

    local = taps(x)
    options = {} if normalize is F.normalize else dict(normalize=normalize)
    key = self.local_keys(local, **options)
    phrase = local if bridge is None else taps(bridge)
    hist = normalize(
        linear(F.pad(phrase[:, :, :224], (0, 32)), self.write).float(), dim=-1
    )
    first = self.net.layers[0]
    if state_fn is None:
        first.grouped = group
        self.memory = first(raw, hist)
    else:
        self.memory = state_fn(first, hist, group)
    z = (
        (x if bridge is None else bridge * 0.01)
        + linear(phrase, self.mix) * 0.04
        + linear(self.memory.bfloat16(), first.read) * 0.25
    )
    if skip is not None:
        z = z + skip
    return z, key, hist


def apply_layer(self, x, layout):
    # Chunked training supplies its own absolute position and gathered history.
    if hasattr(layout, "geom"):
        from stack import Block

        return Block.forward(self, x, layout)
    return rotate44.block(self, x, layout)


def attach(net):
    net.forward = MethodType(forward, net)
    for m in net.lower, net.upper:
        for layer in m.net.layers[1:5]:
            layer.forward = MethodType(apply_layer, layer)
    return net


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
    layout, group = prepare(x)
    h, k, hist = features(a, x, layout, group)
    history, ask, _ = a.align(h, hist, a.memory)
    ids, conf = a.locate35(k, history, ask, allq)
    self.lower_ids = ids
    # Same routing, parameter shapes, and execution budget for the depth control.
    bridge, skip = a.read(
        a.bank33(h, x, allq), ids, conf, "hot" if self.drop_lower else "joint"
    )
    if self.tag == "detached":
        skip = skip.detach()
    h, k, hist = features(b, x, layout, group, bridge, skip)
    history, ask, _ = b.align(h, hist, b.memory)
    chosen, conf = b.locate35(k, history, ask.index_select(1, q), q)
    self.candidates = b.candidates
    z = b.read(b.bank33(h, x, q), chosen, conf, "hot" if self.drop_upper else "joint")
    return z, chosen, {}
