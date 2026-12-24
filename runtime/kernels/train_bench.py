"""Compare complete optimizer updates on a fixed PG19 training stream."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from block35.data35 import sample

from .evaluate import WEIGHTS
from .model import load
from .update import Trainer


def inputs(args):
    root = Path("block60/data")
    buf = (root / "train00.bin").read_bytes()
    expected = json.loads((root / "manifest.json").read_text())["files"]["train00.bin"]
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError("invalid training shard")
    data = np.frombuffer(buf, dtype="<u2").reshape(-1, 8192)
    for i in range(args.steps + args.warmup):
        if args.task == "lm":
            raw = data[i : i + 1, : args.length].astype(np.int64)
            q = np.arange(args.length - 1)
            y = raw[:, 1:]
        else:
            raw, q, y, _ = sample(
                data,
                np.random.default_rng(3901 + i),
                args.length,
                1,
                "copy",
                "train",
                row=[i],
                count=64,
            )
        yield tuple(torch.as_tensor(a, device=args.device) for a in (raw, q, y[0]))


def run(args):
    torch.set_num_threads(2)
    net = load(WEIGHTS, args.device).train()
    batches = list(inputs(args))
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else torch.mps.synchronize
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    trainer = Trainer(net, graph=not args.eager, original=args.original)
    step = trainer.step
    results = []
    for batch in batches[: args.warmup]:
        results.append(step(batch))
    sync()
    times = []
    for batch in batches[args.warmup :]:
        begin = time.perf_counter()
        results.append(step(batch))
        sync()
        times.append(time.perf_counter() - begin)
    stats = torch.stack(results).cpu()
    if not torch.isfinite(stats).all():
        raise RuntimeError("nonfinite loss or gradient")
    print(
        json.dumps(
            {
                "device": args.device,
                "task": args.task,
                "length": args.length,
                "mode": "original"
                if args.original
                else "graph"
                if trainer.capture
                else "eager",
                "graph_replays": trainer.replays,
                "labels": len(batches[0][-1]),
                "warmup": args.warmup,
                "steps": args.steps,
                "tokens_s": args.length * args.steps / sum(times),
                "median_ms": 1000 * statistics.median(times),
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20
                if cuda
                else None,
                "ms": [round(t * 1000, 3) for t in times],
                "loss": stats[:, 0].tolist(),
                "norm": stats[:, 1].tolist(),
            }
        ),
        flush=True,
    )
    if args.profile:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            step(batches[-1])
            sync()
        print(
            prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=16, max_name_column_width=60
            )
        )
        print(
            prof.key_averages().table(
                sort_by="self_cpu_time_total", row_limit=10, max_name_column_width=60
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cuda", "mps"])
    p.add_argument(
        "--length", type=int, default=8192, choices=[512, 1024, 2048, 4096, 8192]
    )
    p.add_argument("--task", choices=["lm", "copy"], default="lm")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--original", action="store_true")
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.steps < 1 or args.warmup < 1 or args.steps + args.warmup > 2048:
        p.error("require positive steps and warmup within the first 2048 rows")
    if args.profile and args.device != "cuda":
        p.error("--profile requires CUDA")
    if args.device == "cuda" and not (args.original or args.eager) and args.warmup < 3:
        p.error("use at least three warmup steps for graph capture")
    run(args)
