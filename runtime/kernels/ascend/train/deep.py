"""Opt-in, single-sequence 8192-token training for the published U4 and Full12."""

from functools import partial

import torch
from fast53 import output
from flash74 import Fused as FullLayout
from share53 import inputs, prepare
from stack import norm, static_layout

from .address import locate
from .ce import Fused
from .native import normalize
from .native import window as taps
from .projections import (
    GLOBAL,
    READER,
    WINDOW,
    T,
    block,
    ledger_layout,
    project,
    scales,
)
from .reader import read
from .state import align, state


def _validate(row, net):
    if not net.training or not torch.is_grad_enabled():
        raise ValueError("use the model's normal forward for evaluation")
    if row.shape != (T,) or row.dtype != torch.long or not row.is_contiguous():
        raise ValueError("training requires one contiguous row of 8192 int64 token IDs")


def full_objective(net, tiled=False):
    from . import queued

    run_block = queued.block if tiled else block
    layout = FullLayout(T, T)
    coeff = scales(layout)

    def loss(row):
        _validate(row, net)
        t = row.npu()
        x = net.embed(t[None]).bfloat16()
        for layer in net.layers:
            x = run_block(layer, x, GLOBAL, coeff, layout.mask, causal=True)
        h = norm(x[0, :-1], net.final)
        return Fused.apply(h, net.embed.weight.bfloat16(), t[1:], 2048)

    return loss


def folio_objective(net, exploration_loss, tiled=False):
    from . import queued

    run_block = queued.block if tiled else block
    state_fn = partial(state, tiled=True) if tiled else state
    project_taps = queued.Taps.apply if tiled else None
    device = net.lower.unit.device
    window = static_layout("W", 1, T, 64, 512, True, 4, 64, device)
    window_coeff = scales(window)
    q = torch.arange(T, device=device)

    def module(layer, raw, embedded, value, layout, group, bridge=None, skip=None):
        lower = layer is net.lower
        features = queued.inputs if tiled else inputs
        z, key, hist = features(
            layer,
            raw,
            group,
            embedded,
            bridge,
            skip,
            normalize=normalize,
            window_fn=taps,
            state_fn=state_fn,
            project_taps=project_taps,
        )
        mask, coeff = layout
        h = run_block(layer.net.layers[1], z, GLOBAL, coeff, mask)
        history, ask, _ = (
            align(layer, h, hist, layer.memory)
            if tiled
            else layer.align(h, hist, layer.memory, normalize=normalize)
        )
        chosen, conf = locate(layer, key, history, ask, lower, q, tiled=tiled)
        for local in layer.net.layers[2:5]:
            h = run_block(local, h, WINDOW, window_coeff, window.mask)
        a, k, v = (
            queued.project(layer.net.layers[-1], h)
            if tiled
            else project(layer.net.layers[-1], h, READER, None)
        )
        bank = torch.cat((value, v.flatten(2)[..., 64:]), -1)
        y, head = read(
            layer,
            a,
            k.flatten(2),
            bank,
            chosen,
            conf,
            q,
            (2 if lower else 3) if tiled else lower,
        )
        if tiled:
            return queued.combine(layer, h, y, head, lower), chosen
        return (
            layer.combine(h, y, head) if lower else output(layer, h, y, head)
        ), chosen

    def loss(row):
        _validate(row, net)
        if net.drop_lower or net.drop_upper:
            raise ValueError("both sparse readers must be active")
        if net.explore not in (0, 1, 2):
            return exploration_loss(row)
        net.lower.explore = net.upper.explore = net.explore
        raw = row.to(device)[None]
        # Both blocks share the embedding and the exact value channel.
        embedding = net.lower.net.embed(raw)
        embedded = embedding.bfloat16()
        value = normalize(embedding[..., :64].float()).bfloat16()
        if tiled:
            shared, group = queued.prepare(raw)
        else:
            layout, group = prepare(raw)
            ledger_layout(layout)
            shared = layout.mask, scales(layout)
        (bridge, skip), net.lower_ids = module(
            net.lower, raw, embedded, value, shared, group
        )
        h, chosen = module(net.upper, raw, embedded, value, shared, group, bridge, skip)
        # Keep the final query in the vector tiles, with zero loss weight.
        # Causality prevents it from contributing to earlier outputs.
        net.upper_ids = chosen[:, :-1]
        net.candidates = net.upper.candidates[:, :-1]
        v = net.upper.net.embed.weight
        w = torch.cat([0.16 * normalize(v[:, :64].float()), v[:, 64:]], -1).bfloat16()
        return Fused.apply(h[0, :-1], w, raw[0, 1:], 2048)

    return loss
