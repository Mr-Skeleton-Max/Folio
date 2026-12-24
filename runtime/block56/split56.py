"""Separate module lifetimes while preserving both residual adjoints."""

import time
import torch
import ooc53, engine54
from contextlib import contextmanager


def boundary(t, m, raw, *rest):
    if t.block:
        return t.run_block(t, m, raw, *rest)
    if not t.reverse:
        result = t.run_block(t, m, raw)
        stored = []
        for v in result:
            buf = torch.empty(v.shape, dtype=v.dtype, pin_memory=True)
            buf.copy_(v, non_blocking=True)
            stored.append(buf)
            t.sent += buf.nbytes
            t.bridge_size += buf.nbytes
        t.bridges[t.s] = stored
        return result
    t.lower = (m, raw)
    cached = t.bridges.pop(t.s)
    t.received += sum(v.nbytes for v in cached)
    t.leaves = tuple(
        v.to(raw.device, non_blocking=True).requires_grad_() for v in cached
    )
    return t.leaves


def segment(t, net, s, reverse, tail):
    if s >= getattr(t, "cut", 0):
        return ooc53.segment(t, net, s, reverse, tail)
    if not hasattr(t, "bridges"):
        t.bridges = {}
        t.bridge_size = 0
    t.run_block = ooc53.block
    try:
        ooc53.block = boundary
        z, scale = ooc53.segment(t, net, s, reverse, tail)
    finally:
        ooc53.block = t.run_block
    if not reverse:
        return z, scale
    # Complete the upper VJP before allocating any lower activation graph.
    if t.wait:
        start = time.perf_counter()
        t.wait.result()
        t.waited += time.perf_counter() - start
    gs = [g.to(x.device, non_blocking=True) for x, g in t.outputs]
    t.received += sum(g.nbytes for g in gs)
    torch.autograd.backward(
        [z] + [x for x, _ in t.outputs], [torch.full_like(z, scale)] + gs
    )
    t.outputs.clear()
    loss = z.detach().requires_grad_()
    del gs, z
    t.block = 0
    result = t.run_block(t, *t.lower)
    for v, y in zip(t.leaves, result, strict=True):
        if v.grad is None:
            raise RuntimeError("missing cross-module adjoint")
        # The regular back pass accepts a mix of host and on-device gradients.
        t.outputs.append((y, v.grad))
        t.received -= v.grad.nbytes
    del t.lower, t.leaves
    return loss, scale


@contextmanager
def split(enabled):
    original = engine54.segment
    try:
        if enabled:
            engine54.segment = segment
        yield
    finally:
        engine54.segment = original
