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
    if mode not in ("base", "fast", "deep", "tiled"):
        raise ValueError("unknown training mode")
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
            events.append((name(*args) if callable(name) else name, a, b))
            return z

        setattr(obj, fn, staticmethod(tagged) if static else tagged)

    if mode in ("deep", "tiled"):
        from . import address, deep, native, projections, queued, reader

        impl = queued if mode == "tiled" else deep

        wrap(impl, "prepare", "layout")
        wrap(deep, "state", "state")
        wrap(impl, "inputs", "features+state")
        wrap(
            impl,
            "block",
            lambda layer, x, kind, *_: "ledger" if kind == deep.GLOBAL else "window",
        )
        wrap(deep, "locate", "route")
        wrap(impl, "project", "reader_projection")
        wrap(
            deep,
            "read",
            lambda *args: "read_lower" if args[-1] in (True, 2) else "read_upper",
        )
        wrap(
            reader,
            "matrix_forward" if mode == "tiled" else "lower_forward",
            "read_matrix.inner" if mode == "tiled" else "read_lower.inner",
        )
        if mode == "tiled":
            wrap(queued, "combine", "reader_output")
            wrap(deep, "align", "align")
            for name in ("forward", "backward"):
                wrap(address.ActiveMatch, name, "Match." + name, True)
            wrap(
                queued.Layer,
                "backward",
                lambda ctx, *_: (
                    "window.backward" if ctx.mode == 1 else "ledger.backward"
                ),
                True,
            )
            for op in (queued.Pre, queued.Post):
                wrap(op, "backward", op.__name__ + ".backward", True)
        for cls in (
            address.Encode,
            address.Rank,
            reader.Read,
            native._Normalize,
            projections._Packed,
        ):
            for fn in ["forward", "backward"]:
                wrap(cls, fn, cls.__name__ + "." + fn, True)
        wrap(address.LowerRank, "forward", "LowerRank.forward", True)
    wrap(share53, "prepare", "layout")
    wrap(engine53, "contiguous_read", "read")
    loss = objective(
        net, False, mode != "base", deep=mode == "deep", tiled=mode == "tiled"
    )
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
        if mode == "base":
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        else:
            opt.clip_grad_norm_fused_(1.0)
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
