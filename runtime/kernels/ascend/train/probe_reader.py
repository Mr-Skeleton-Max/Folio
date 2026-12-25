"""Time both isolated sparse readers on real activations and loss gradients."""

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

from . import bench, deep, reader


def capture(row):
    net = bench.model(False)
    loss = bench.objective(net, False, True, tiled=True)
    calls = []

    def record(*args):
        saved = list(args)
        for j in (1, 2, 3, 5):
            saved[j] = args[j].detach().requires_grad_()
        y, head = reader.read(*args)
        gradients = []
        torch.autograd.graph.register_multi_grad_hook(
            (y, head), lambda pair: gradients.extend(g.detach() for g in pair)
        )
        calls.append((saved, gradients))
        return y, head

    with patch.object(deep, "read", record):
        loss(bench.training_rows(row + 1)[row]).backward()
    torch.npu.synchronize()
    assert len(calls) == 2 and all(len(grad) == 2 for _, grad in calls)
    return calls


def check_reader(call):
    """Compare to differentiable FP32 attention with a single joint softmax."""
    args, gradients = call
    layer, a, k, v, chosen, conf, q, _ = args
    params = (a, k, v, conf, layer.cold, layer.offset)
    positions = q[None, :, None]
    # Pages sharing one KV source stress the atomic accumulation. The
    # boundary pages can straddle the first row of the local window.
    repeat = torch.arange(4, device=q.device).view(1, 1, 4) * 4
    for case, pages in [
        ("selected", chosen),
        ("local", torch.full_like(chosen, -1)),
        ("shared", repeat.expand_as(chosen).contiguous()),
        ("boundary", (positions - 66 - repeat).clamp_min(-1)),
    ]:
        inputs = (layer, a, k, v, q, pages, conf)
        ref = reader.lower_forward(*inputs)[:2]
        cur = reader.read(layer, a, k, v, pages, conf, q, args[-1])
        ref_grad = torch.autograd.grad(ref, params, grad_outputs=gradients)
        cur_grad = torch.autograd.grad(cur, params, grad_outputs=gradients)

        def relative(x, y):
            return float((x.float() - y.float()).norm()) / max(
                float(x.float().norm()), 1e-10
            )

        errors = {
            name: relative(x, y)
            for name, x, y in zip(
                ("output", "direct", "dq", "dk", "dv", "dconf", "dcold", "doffset"),
                ref + ref_grad,
                cur + cur_grad,
            )
        }
        yield {"case": case, "relative": errors}
        assert max(errors.values()) < 0.01


def profile(step, directory):
    p = torch_npu.profiler
    config = p._ExperimentalConfig(
        profiler_level=p.ProfilerLevel.Level1, aic_metrics=p.AiCMetrics.PipeUtilization
    )
    directory.mkdir(parents=True, exist_ok=False)
    with p.profile(
        activities=[p.ProfilerActivity.CPU, p.ProfilerActivity.NPU],
        experimental_config=config,
        on_trace_ready=p.tensorboard_trace_handler(str(directory)),
        record_shapes=True,
    ):
        for _ in range(3):
            step()
        torch.npu.synchronize()
    (path,) = directory.glob("*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["Type"] == "BatchMatMulV2"]
    if not rows:
        return {"bmm_count": 0, "bmm_us": 0, "mac_us": 0}

    def total(k):
        return sum(float(r[k]) for r in rows)

    def weighted(k, w):
        return sum(float(r[k]) * float(r[w]) for r in rows) / total(w)

    return {
        "bmm_count": len(rows) // 3,
        "bmm_us": total("Duration(us)") / 3,
        "mac_us": total("aic_mac_time(us)") / 3,
        "cube_percent": weighted("cube_utilization(%)", "Duration(us)"),
        "mac_ratio": weighted("aic_mac_ratio", "aicore_time(us)"),
    }


def measure(call, steps, directory):
    args, gradients = call
    params = [args[j] for j in (1, 2, 3, 5)] + [args[0].cold, args[0].offset]

    def step(middle=None):
        out = deep.read(*args)
        if middle is not None:
            middle.record()
        return torch.autograd.grad(out, params, grad_outputs=gradients)

    for _ in range(6):
        step()
    events = [torch.npu.Event(enable_timing=True) for _ in range(2 * steps + 1)]
    torch.npu.synchronize()
    events[0].record()
    for j in range(steps):
        step(events[j * 2 + 1])
        events[j * 2 + 2].record()
    torch.npu.synchronize()
    times = [a.elapsed_time(b) for a, b in itertools.pairwise(events)]
    result = {
        "forward_ms": statistics.median(times[::2]),
        "backward_ms": statistics.median(times[1::2]),
        "pages_per_query": float((args[4] >= 0).sum(-1).float().mean()),
    }
    if directory:
        result.update(profile(step, directory))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("card", type=int)
    cli.add_argument("--row", type=int, default=2)
    cli.add_argument("--steps", type=int, default=64)
    cli.add_argument(
        "--profile", type=Path, help="Fresh directory for hardware counters"
    )
    cli.add_argument(
        "--check",
        action="store_true",
        help="Check reader outputs and gradients instead of timing",
    )
    options = cli.parse_args()
    if options.steps < 1 or options.row < 0:
        cli.error("expected positive steps and a nonnegative training row")
    bench.setup(options.card)
    for block, call in enumerate(capture(options.row)):
        if options.check:
            for result in check_reader(call):
                print(
                    json.dumps(
                        dict(card=options.card, block=block, row=options.row, **result)
                    ),
                    flush=True,
                )
            continue
        directory = options.profile / str(block) if options.profile else None
        result = measure(call, options.steps, directory)
        print(
            json.dumps(
                dict(
                    card=options.card,
                    block=block,
                    row=options.row,
                    steps=options.steps,
                    **result,
                )
            ),
            flush=True,
        )
