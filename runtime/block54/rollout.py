"""Fixed resident suffix, selectively spill preceding tiles."""

from contextlib import nullcontext
import numpy as np
import torch
import time
from sweep import Ordered, CompactGraph
from advanced import scope, schedule
from ooc53 import segment


def tune(net, x, c, mode):
    style, nkeep, look, limit, flush = mode.split("_")
    tape = CompactGraph(x, c, False)
    tape.offsets = np.full(len(x), -1, np.int32)
    bus = Ordered(int(look), int(limit), int(flush), 0)
    tape.bus = bus
    bus.key = (len(x), c, mode)
    start = time.perf_counter()
    loss = 0.0
    for s in range(0, len(x), c):
        spill = s + c * int(nkeep) < len(x)
        bus.active = spill
        with (
            scope(net, style if spill else ""),
            torch.autograd.graph.saved_tensors_hooks(bus.pack, bus.unpack)
            if spill
            else nullcontext(),
        ):
            z, a = segment(tape, net, s, False, False)
        loss = loss + z * a
        bus.submit()
        if s + c * (int(nkeep) + 1) == len(x):
            bus.begin()
    bus.fill()
    mid = time.perf_counter()
    loss.backward()
    bus.finish()
    val = float(loss)
    end = time.perf_counter()
    schedule[bus.key] = bus.actual
    tape.stats = dict(
        mib=bus.sizes / 2**20,
        hits=bus.hits,
        misses=bus.misses,
        fw=mid - start,
        bw=end - mid,
        orders=len(bus.orders),
        used=len(bus.actual),
    )
    del tape.bus
    return val, tape
