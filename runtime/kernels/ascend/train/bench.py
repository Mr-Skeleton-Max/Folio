"""Matched on-device next-token training for the two published mixed checkpoints."""

import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import engine53
import full74
import numpy as np
import torch
import torch_npu
from residual51 import ResidualStack
from stack import optimizer, setup

from .resident import objective


def model(full):
    if full:
        return full74.build()
    net = ResidualStack("identity", 3501)
    net.load_state_dict(
        torch.load(
            "block52/exp1/identity-mixed-final.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    return engine53.accelerate(net.npu().train().activate())


def training_rows(count):
    root = Path("block60/data")
    raw = (root / "train00.bin").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != json.loads((root / "manifest.json").read_text())["files"]["train00.bin"]
    ):
        raise ValueError("unexpected train00.bin")
    data = np.frombuffer(raw, dtype="<u2").reshape(-1, 8192)
    if not 1 <= count <= len(data):
        raise ValueError("invalid PG19 row count")
    return torch.from_numpy(data[:count].astype(np.int64))


def run(card, arm, mode, steps, trace, explore=0):
    setup(card)
    full = arm == "full"
    net = model(full)
    net.explore = explore
    loss = objective(
        net, full, mode != "base", deep=mode == "deep", tiled=mode == "tiled"
    )
    opt = optimizer(net)
    rows = training_rows(steps + 5)

    def step(i, events=None):
        def mark():
            if events is not None:
                ev = torch.npu.Event(enable_timing=True)
                ev.record()
                events.append(ev)

        mark()
        opt.zero_grad(set_to_none=False)
        z = loss(rows[i])
        mark()
        z.backward()
        mark()
        norm = (
            opt.clip_grad_norm_fused_(1.0)
            if mode != "base"
            else torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        )
        opt.step()
        mark()
        return torch.stack((z.detach(), norm))

    for g in opt.param_groups:
        g["lr"] = 1e-5
    for i in range(4):
        step(i)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    metrics = []
    times = []
    parts = []
    for i in range(4, steps + 4):
        e = []
        st = time.perf_counter()
        metrics.append(step(i, e))
        torch.npu.synchronize()
        times.append((time.perf_counter() - st) * 1000)
        parts.append([a.elapsed_time(b) for a, b in itertools.pairwise(e)])
    print(
        json.dumps(
            {
                "card": card,
                "arm": arm,
                "mode": mode,
                "explore": explore,
                "tps": 8192000 / np.mean(times),
                "ms": np.mean(times),
                "parts": np.mean(parts, axis=0).tolist(),
                "peak": torch.npu.max_memory_allocated() / 2**20,
                "times": times,
                "metrics": torch.stack(metrics).cpu().tolist(),
            },
            allow_nan=False,
        ),
        flush=True,
    )
    if trace:
        p = torch_npu.profiler
        with p.profile(
            activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
            on_trace_ready=p.tensorboard_trace_handler(trace),
            record_shapes=True,
        ):
            step(steps + 4)
            torch.npu.synchronize()
        print("profile complete")


if __name__ == "__main__":
    card, arm, mode, n, *trace = sys.argv[1:]
    if not 1 <= int(n) <= 2043:
        raise ValueError("use 1 to 2043 measured steps")
    if arm == "explore":
        phases = [(2, "fast"), (2, "deep"), (1, "deep"), (1, "fast")]
        if mode == "reverse":
            phases.reverse()
        elif mode != "forward":
            raise ValueError("use forward or reverse for exploration")
        for probes, path in phases:
            run(int(card), "folio", path, int(n), None, probes)
    elif arm in ("paired", "crossover", "layers"):
        pairs = [
            ("folio", "base"),
            ("folio", "fast"),
            ("full", "fast"),
            ("full", "base"),
        ]
        if arm == "layers":
            pairs = [
                ("folio", "deep"),
                ("folio", "tiled"),
                ("full", "tiled"),
                ("full", "deep"),
            ]
        if arm == "crossover":
            pairs = [
                ("folio", "fast"),
                ("folio", "deep"),
                ("full", "deep"),
                ("full", "fast"),
            ]
        if mode == "reverse":
            pairs.reverse()
        elif mode != "forward":
            raise ValueError("use forward or reverse for paired runs")
        for a, m in pairs:
            run(int(card), a, m, int(n), None)
    else:
        assert arm in ("full", "folio") and mode in ("base", "fast", "deep", "tiled")
        run(int(card), arm, mode, int(n), trace[0] if trace else None)
