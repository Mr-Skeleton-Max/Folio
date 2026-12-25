"""Standalone event probes. Timed runs exclude these hooks."""

import json
import sys
from collections import defaultdict

import cold53
import engine53
import fusion35
import match53
import numpy as np
import share53
import torch

from . import gate
from .bench import model, objective, optimizer, setup


def measure(card, mode):
    setup(card)
    net = model(False)
    loss = objective(net, False, mode == "fast")
    opt = optimizer(net)
    x = torch.from_numpy(
        np.fromfile("block60/data/train00.bin", dtype="<u2", count=8192 * 12).astype(
            np.int64
        )
    ).reshape(-1, 8192)
    events = []

    def wrap(obj, fn, name, static=False):
        orig = getattr(obj, fn)

        def tagged(*args, **kwargs):
            a, b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            z = orig(*args, **kwargs)
            b.record()
            events.append((name, a, b))
            return z

        setattr(obj, fn, staticmethod(tagged) if static else tagged)

    wrap(share53, "prepare", "layout")
    wrap(engine53, "contiguous_read", "read")
    wrap(net.train_head, "forward", "vocab", True)
    wrap(match53, "candidates", "bucket")
    wrap(fusion35, "compose", "scan")
    for cls in [
        match53.Match,
        gate.Gate,
        cold53.Scores,
        cold53.Values,
        fusion35.Filter,
    ]:
        for fn in ["forward", "backward"]:
            wrap(cls, fn, cls.__name__ + "." + fn, True)
    for layer in [net.lower, net.upper]:
        wrap(layer, "bank33", "window+bank")
        wrap(layer, "align", "align")
        wrap(layer, "locate35", "route")
        wrap(layer.net.layers[0], "forward", "state")
        wrap(layer.net.layers[1], "forward", "ledger")
    for g in opt.param_groups:
        g["lr"] = 1e-5
    results = defaultdict(list)
    for i, row in enumerate(x):
        events.clear()
        opt.zero_grad(set_to_none=False)
        z = loss(row)
        z.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        torch.npu.synchronize()
        d = defaultdict(float)
        for name, a, b in events:
            d[name] += a.elapsed_time(b)
        if i >= 4:
            for name, v in d.items():
                results[name].append(v)
    print(
        json.dumps({name: round(float(np.mean(v)), 4) for name, v in results.items()})
    )


if __name__ == "__main__":
    measure(int(sys.argv[1]), sys.argv[2])
