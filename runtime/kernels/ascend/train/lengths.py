"""Matched full updates at 8k and continuous 32k on a single Ascend device."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from stack import optimizer, setup
from task import corpus

from .bench import model
from .resident import objective
from .stream import backward


def measure(data, n, steps):
    net = model(False)
    opt = optimizer(net)
    for group in opt.param_groups:
        group["lr"] = 1e-5
    resident = objective(net, tiled=True) if n == 8192 else None
    digest = hashlib.sha256()
    times, metrics, peaks = [], [], []
    for i in range(steps + 4):
        j = 1024 + 128 * i
        raw = torch.from_numpy(data[j : j + n // 8192].reshape(-1).astype(np.int64))
        if len(raw) != n:
            raise ValueError("not enough training rows for this step count")
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        if resident is not None:
            loss = resident(raw)
            loss.backward()
            tape = None
        else:
            loss, tape = backward(net, raw, None, True, 11264, matrix="direct")
        norm = opt.clip_grad_norm_fused_(1.0)
        opt.step()
        torch.npu.synchronize()
        ms = (time.perf_counter() - start) * 1000
        if i >= 4:
            times.append(ms)
            peaks.append(torch.npu.max_memory_allocated() / 2**20)
            digest.update(raw.numpy().tobytes())
            metrics.append((float(loss), float(norm)))
        del tape, loss
    return {
        "n": n,
        "tps": n * 1000 / np.mean(times),
        "ms": np.mean(times),
        "peak": max(peaks),
        "digest": digest.hexdigest(),
        "times": times,
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=int)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("expected a positive number of measured steps")
    setup(args.card)
    data = corpus("../train")
    for n in (32768, 8192) if args.reverse else (8192, 32768):
        result = measure(data, n, args.steps)
        print(json.dumps(dict(card=args.card, **result), allow_nan=False), flush=True)
