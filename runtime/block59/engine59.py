"""Per-module history deadlines and exact reuse of continuous residual outputs."""

from contextlib import contextmanager
import torch
import async56, direct55, engine54, engine57, split56
from engine57 import LONG
from stack import Block


class Residual(torch.autograd.Function):
    """Reuse the exact rounded output. Rebuild only factors required by the VJP."""

    @staticmethod
    def forward(ctx, h, gamma, u, v, saved):
        ctx.save_for_backward(h, gamma, u, v)
        return saved

    @staticmethod
    def backward(ctx, g):
        dh, dgamma, du, dv = direct55.FF.backward(ctx, g)
        return g + dh, dgamma, du, dv, None


def restore(h, layer, saved):
    return Residual.apply(
        h,
        layer.ffn.bfloat16(),
        layer.gate.weight.bfloat16(),
        layer.down.weight.bfloat16(),
        saved.detach(),
    )


def send_upper(t):
    # Same single FIFO worker and order within each bank. A new event fences
    # just the upper gradients. The lower module has a separate consumption point.
    tx = t.send_stream
    tx.wait_stream(torch.npu.current_stream())
    pending = []
    with torch.npu.stream(tx):
        for y, d, sel, key in t.inputs:
            if y.grad is None:
                continue
            cpu = torch.empty(y.shape, dtype=y.dtype, pin_memory=True)
            y.grad.record_stream(tx)
            cpu.copy_(y.grad, non_blocking=True)
            pending.append((cpu, d, sel, key))
            t.sent += cpu.nbytes
            t.stats["early_gib"] += cpu.nbytes / 2**30
        event = tx.record_event()
    t.inputs.clear()
    t.upper_wait = (
        t.worker.submit(async56.finish, t, event, pending) if pending else None
    )


@contextmanager
def changes(net, priority, residual, wide):
    original, oldtail, oldblock = split56.segment, direct55.tail, Block.forward
    saved = {}
    count = 0
    traffic = 0

    def layers(layer, x, layout):
        nonlocal traffic
        t = getattr(layout, "tape", None)
        if t is None or t.s >= getattr(t, "cut", 0):
            return oldblock(layer, x, layout)
        tag = t.s, t.block, layout.i
        if not t.reverse:
            out = oldblock(layer, x, layout)
            buf = torch.empty(out.shape, dtype=out.dtype, pin_memory=True)
            buf.copy_(out, non_blocking=True)
            saved[tag] = buf
            t.sent += buf.nbytes
            traffic += buf.nbytes
            return out
        buf = saved.pop(tag)
        t.received += buf.nbytes
        cached = buf.to(x.device, non_blocking=True)
        prior = direct55.tail
        direct55.tail = lambda h, layer: restore(h, layer, cached)
        try:
            return direct55.feed(layer, x, layout)
        finally:
            direct55.tail = prior

    def segment(t, model, s, reverse, tail):
        if not reverse or s >= getattr(t, "cut", 0):
            return original(t, model, s, reverse, tail)
        # split56 saves both outputs at the inter-module boundary.
        run = split56.ooc53.block
        lower_wait = t.wait
        if priority:
            t.stats.setdefault("early_gib", 0.0)
            t.wait = getattr(t, "upper_wait", lower_wait)

        def launch(tape, m, *args):
            nonlocal count
            if tape.block:
                return run(tape, m, *args)
            if priority:
                t.wait = lower_wait
                send_upper(t)
            if not residual:
                return run(tape, m, *args)
            skip = t.leaves[1].detach()

            def reuse(h, layer):
                nonlocal count
                if layer is net.lower.net.layers[-1]:
                    count += 1
                    return restore(h, layer, skip)
                return oldtail(h, layer)

            direct55.tail = reuse
            try:
                return run(tape, m, *args)
            finally:
                direct55.tail = oldtail

        split56.ooc53.block = launch
        try:
            result = original(t, model, s, reverse, tail)
        finally:
            split56.ooc53.block = run
            t.run_block = run
        if not s:
            assert not saved
            if residual:
                assert count == t.cut // t.n, (count, t.cut, t.n)
            t.stats.update(skip_hits=count, residual_gib=traffic / 2**30)
        return result

    try:
        split56.segment = segment
        if wide:
            Block.forward = layers
        yield
    finally:
        split56.segment = original
        Block.forward = oldblock


def backward_stream(net, x, c=32768, policy=LONG, last_only=False, mode="fast"):
    if mode == "fast":
        return engine57.backward_stream(net, x, c, policy, last_only, "fast")
    if mode not in ("priority", "residual", "combined", "wide"):
        raise ValueError(mode)
    with (
        engine54._lock,
        changes(net, mode != "residual", mode != "priority", mode == "wide"),
    ):
        return engine57.backward_stream(net, x, c, policy, last_only, "fast")
