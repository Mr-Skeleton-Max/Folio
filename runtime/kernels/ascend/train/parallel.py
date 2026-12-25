"""Two-card, fixed 8192 tokens per rank, matched training benchmark on one node."""

import json
import os
import sys
import time

import torch
import torch.distributed as dist

from .bench import model, objective, optimizer, setup, training_rows


def _grads(opt):
    # NpuFusedAdamW packs active gradients on its first clip. Subsequent
    # updates reuse the same storage through zero_grad(set_to_none=False).
    if not opt.is_params_grads_combined:
        opt._maybe_init_combined_params_and_grads()
    combined = [x for x in opt.get_combined_grads() if x is not None]
    if len(combined) != 1 or combined[0].dtype != torch.float32:
        raise ValueError("expected one packed FP32 gradient")
    if combined[0].numel() != sum(
        p.numel()
        for group in opt.param_groups
        for p in group["params"]
        if p.grad is not None
    ):
        raise ValueError("this benchmark requires unpadded gradients")
    return combined[0]


@torch.no_grad()
def average(opt, check=False):
    grad = _grads(opt)
    if check:
        # Check the communicated flat layout against a separate packed copy
        # of the individual parameter gradients, including the shared embedding.
        params = [
            p
            for group in opt.param_groups
            for p in group["params"]
            if p.grad is not None
        ]

        def flatten():
            return torch.cat([p.grad.flatten() for p in params])

        ref = flatten()
        dist.all_reduce(ref)
        ref.mul_(0.5)
    dist.all_reduce(grad)
    grad.mul_(0.5)
    if check and not torch.equal(flatten(), ref):
        raise RuntimeError("flat gradient communication mismatch")
    # Independent FP32 reductions can differ in the last bit. Apply the
    # same clipping coefficient to both replicas before updating AdamW.
    norm = grad.square().sum().sqrt()
    dist.broadcast(norm, src=0)
    grad.mul_((norm + 1e-6).reciprocal().clamp_max_(1.0))
    return norm


def run(rank, arm, mode, steps):
    rows = training_rows(2 * (steps + 4))[rank::2]
    full = arm == "full"
    net = model(full)
    loss = objective(net, full, True, deep=mode == "deep", tiled=mode == "tiled")
    opt = optimizer(net)
    for group in opt.param_groups:
        group["lr"] = 1e-5

    times, comm, metrics = [], [], []
    for i, row in enumerate(rows):
        if i == 4:
            torch.npu.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
        start, stop = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        t = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        z = loss(row)
        z.backward()
        start.record()
        norm = average(opt, check=i == 0)
        stop.record()
        opt.step()
        metrics.append(torch.stack((z.detach(), norm)))
        torch.npu.synchronize()
        if i >= 4:
            times.append((time.perf_counter() - t) * 1000)
            comm.append(start.elapsed_time(stop))
    peak = torch.npu.max_memory_allocated() / 2**20
    param = next(t for t in opt.get_combined_params() if t is not None)
    other = param.clone()
    dist.broadcast(other, src=0)
    if not torch.equal(param, other):
        raise RuntimeError("replica parameters diverged")
    print(
        json.dumps(
            {
                "rank": rank,
                "arm": arm,
                "mode": mode,
                "steps": steps,
                "peak": peak,
                "grad_bytes": _grads(opt).numel() * 4,
                "times": times,
                "sync_clip": comm,
                "metrics": torch.stack(metrics).cpu().tolist(),
            },
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    arm, mode, n = sys.argv[1:]
    if (
        arm not in ("folio", "full")
        or mode not in ("fast", "deep", "tiled")
        or not 1 <= int(n) <= 1020
    ):
        raise ValueError("expected folio/full, fast/deep/tiled and 1..1020 steps")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["RANK"]) != rank:
        raise ValueError("use two ranks on a single node")
    setup(rank)
    dist.init_process_group("hccl")
    try:
        run(rank, arm, mode, int(n))
    finally:
        dist.destroy_process_group()
