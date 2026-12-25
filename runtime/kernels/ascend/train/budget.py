"""Non-overlapping device-event samples of the two 8k training paths."""

import json
import sys
from collections import defaultdict
from contextlib import ExitStack
from statistics import mean
from unittest.mock import patch

import torch
import torch_npu
from match53 import Match

from .address import Encode, LowerRank, Rank
from .bench import model, objective, optimizer, setup, training_rows
from .ce import Fused
from .projections import _Packed
from .reader import Read
from .state import _Previous


def measure(card, arm):
    if arm not in ("folio", "full"):
        raise ValueError("expected folio or full")
    setup(card)
    full = arm == "full"
    net = model(full)
    loss = objective(net, full, deep=True)
    opt = optimizer(net)
    for group in opt.param_groups:
        group["lr"] = 1e-5
    rows = training_rows(20)
    samples = []
    spans = []

    def event():
        return torch.npu.Event(enable_timing=True)

    def mark(label):
        a, b = event(), event()
        spans.append((label, a, b))
        return a, b

    def wrap(fn, label):
        def measured(*args, **kwargs):
            key = label
            if key == "attention":
                key = (
                    "causal"
                    if full
                    else ("window" if args[0].size(1) == 512 else "ledger")
                )
            a, b = mark(key + ".fwd")
            a.record()
            out = fn(*args, **kwargs)
            b.record()
            # Each selected call creates exactly one differentiable node.
            # Encode's ID tensor is discrete. Rank's first output is integer.
            vals = out if isinstance(out, tuple) else (out,)
            node = next(t.grad_fn for t in vals if t.requires_grad)
            start, end = mark(key + ".bwd")
            node.register_prehook(lambda *_: start.record())
            node.register_hook(lambda *_: end.record())
            return out

        return measured

    with ExitStack() as patches:
        patches.enter_context(
            patch.object(
                torch_npu,
                "npu_fusion_attention",
                wrap(torch_npu.npu_fusion_attention, "attention"),
            )
        )
        # Capture the inherited apply methods before installing the hooks.
        targets = [
            (cls, cls.apply, key)
            for cls, key in [
                (Fused, "vocab"),
                (_Packed, "qkv_layout"),
                (Read, "reader"),
                (_Previous, "state_scan"),
                (Encode, "address"),
                (Match, "address"),
                (LowerRank, "address"),
                (Rank, "address"),
            ]
        ]
        for cls, fn, key in targets:
            patches.enter_context(
                patch.object(cls, "apply", staticmethod(wrap(fn, key)))
            )
        for i, row in enumerate(rows):
            spans.clear()
            a, b = mark("update")
            a.record()
            opt.zero_grad(set_to_none=False)
            z = loss(row)
            z.backward()
            norm = opt.clip_grad_norm_fused_(1.0)
            opt.step()
            b.record()
            torch.npu.synchronize()
            if i < 4:
                continue
            d = defaultdict(float)
            for name, start, end in spans:
                d[name] += start.elapsed_time(end)
            d["other"] = d["update"] - sum(v for k, v in d.items() if k != "update")
            samples.append(dict(d, loss=float(z.detach()), norm=float(norm)))
    print(
        json.dumps(
            {
                "card": card,
                "arm": arm,
                "mode": "deep",
                "mean_ms": {k: mean(r[k] for r in samples) for k in d},
                "steps": samples,
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    measure(int(sys.argv[1]), sys.argv[2])
