"""Matched geometry, routes and supervision for training with / without a CPU adjoint tape."""

import sys, gc, time
import numpy as np
import torch
from torch.nn import functional as F
from replay import log
from stack import setup, optimizer
from task import corpus
from streamtrain import raw_input, ready, grad
from ooc53 import segment, train_stream
from audit53 import ResidentTape
from async53 import PinnedTape


def resident(net, x, c, stop=False):
    tape = ResidentTape(x, c, stop)
    tape.offsets = np.full(len(x), -1, np.int32)
    cost = 0
    for s in range(0, len(x), c):
        loss, scale = segment(tape, net, s, False, False)
        cost = cost + loss * scale
    cost.backward()
    return float(cost), tape


def test(tr, mode, t, c, n, ref, storage=PinnedTape):
    gc.collect()
    torch.npu.empty_cache()
    net = ready()
    opt = optimizer(net)
    ticks = []
    hi = []
    reserved = []
    costs = []
    for i in range(n):
        x = raw_input(tr, t, False, i)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        a = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        if mode == "resident":
            cost, tape = resident(net, x, c)
        else:
            cost, tape = train_stream(net, x, c, False, storage)
        if not i:
            g = grad(net).double()
            if ref is None:
                ref = g, tape.routes
            diff = sum(np.count_nonzero(ref[1][k] != v) for k, v in tape.routes.items())
            log(
                mode=mode,
                n=t,
                chunk=c,
                cos=float(F.cosine_similarity(g, ref[0], dim=0)),
                rel=float((g - ref[0]).norm() / ref[0].norm()),
                route_changes=diff,
                loss=cost,
            )
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        torch.npu.synchronize()
        ticks.append(time.perf_counter() - a)
        hi.append(torch.npu.max_memory_allocated() / 2**20)
        reserved.append(torch.npu.max_memory_reserved() / 2**20)
        costs.append(cost)
        del tape
    log(
        done=mode,
        n=t,
        c=c,
        steps=n,
        tps=float(t / np.mean(ticks[1:])),
        peak=max(hi[1:]),
        reserve=max(reserved[1:]),
        times=ticks,
        losses=costs,
    )
    return ref


def main(mode, storage):
    setup(int(sys.argv[1]))
    tr = corpus("../train")
    for spec in sys.argv[2:]:
        t, c, n = map(int, spec.split("/"))
        baseline = test(tr, "resident", t, c, n, None)
        test(tr, mode, t, c, n, baseline, storage)


if __name__ == "__main__":
    main("pinned", PinnedTape)
