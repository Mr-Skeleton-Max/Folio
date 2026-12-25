"""Matched replay training and full causal attention on the paper's long input rows."""

import gc
import hashlib
import json
import resource
import sys
import time

import common53
import engine55
import engine57
import full74
import numpy as np
import torch
import torch_npu
from flash74 import Attention, Fused

from stack import linear, norm, optimizer, setup
from task import corpus

from . import ce
from .projections import READER, project


def dense(net, raw, layout):
    x = raw.npu()
    h = net.embed(x[None]).bfloat16()
    for layer in net.layers:
        q, k, v = project(layer, h, READER, None)
        qc, qp = q.chunk(2, -1)
        q = torch.cat((qc * layout.scale, qp * layout.left), -1).view_as(h)
        y = Attention.apply(q, k, v.view_as(h), layout)
        h = h + linear(y, layer.out)
        m = torch_npu.npu_swiglu(linear(norm(h, layer.ffn), layer.gate), dim=-1)
        h = h + linear(m, layer.down)
    return ce.Fused.apply(
        norm(h[0, :-1], net.final), net.embed.weight.bfloat16(), x[1:], 2048
    )


def backward(net, raw, layout, deep, bank_mib=None, *, matrix=False):
    if matrix and (layout is not None or bank_mib is None or not deep):
        raise ValueError(
            "matrix replay requires Folio, fused kernels and a bank budget"
        )
    if layout is not None:
        loss = (
            dense(net, raw, layout)
            if deep
            else full74.objective(net, raw, layout, False)
        )
        loss.backward()
        return loss.detach(), None
    previous = getattr(net, "matrix_replay", False)
    net.matrix_replay = matrix
    net.fused_replay = deep
    net.replay_bank_bytes = None if bank_mib is None else bank_mib * 2**20
    try:
        return engine57.backward_stream(net, raw, 32768, (*engine55.BALANCED[:-1], 1))
    finally:
        net.matrix_replay = previous


def compare(net, raw, layout, bank_mib=None, *, matrix=False):
    def evaluate(deep, capacity=None):
        net.zero_grad(set_to_none=True)
        loss, tape = backward(
            net,
            raw,
            layout,
            deep,
            capacity,
            matrix=matrix if capacity is not None else False,
        )
        g = torch.cat(
            [p.grad.flatten() for p in net.parameters() if p.grad is not None]
        )
        pages = {} if tape is None else {k: v.copy() for k, v in tape.routes.items()}
        return float(loss), g, pages

    a, g, old = evaluate(bank_mib is not None)
    b, h, new = evaluate(True, bank_mib)
    assert old.keys() == new.keys()
    changes = sum(np.count_nonzero(old[k] != new[k]) for k in old)
    slots = sum(x.size for x in old.values())
    cos = float(torch.nn.functional.cosine_similarity(g, h, dim=0))
    rel = float((g - h).norm() / g.norm())
    label = "deep" if bank_mib is None else "bank"
    if matrix:
        label = "direct" if matrix == "direct" else "matrix"
    print(
        json.dumps(
            {
                "length": len(raw),
                "full": layout is not None,
                "baseline": a,
                label: b,
                "bank_limit_mib": bank_mib,
                "cosine": cos,
                "rel": rel,
                "slot_changes": changes,
                "slots": slots,
            }
        ),
        flush=True,
    )
    assert abs(a - b) < 1.0e-3 and cos > 0.999 and rel < 0.03 and changes == 0
    if layout is None:
        assert slots == 8 * len(raw)


def run(card, arm, mode, k, steps, bank_mib=8192):
    full = arm == "full"
    matrix = mode in ("matrix", "check-matrix")
    if mode in ("direct", "check-direct"):
        matrix = "direct"
    use_bank = matrix or mode in ("bank", "check-bank")
    if use_bank and (arm != "folio" or bank_mib < 0):
        raise ValueError("bank mode requires folio and a nonnegative budget in MiB")
    if not use_bank and (
        arm not in ("full", "folio") or mode not in ("base", "deep", "check")
    ):
        raise ValueError(
            "expected folio/full and base/deep/check, or folio and [check-]bank/matrix/direct"
        )
    if k not in (32, 64, 128, 256, 512, 768, 1024) or (full and k > 128):
        raise ValueError("use the original dense replay path above 128k")
    capacity = bank_mib if use_bank else None
    setup(card)
    n = 1024 * k
    tr = corpus("../train")
    if steps < 1 or 1024 + 128 * (steps - 1) + n // 8192 > len(tr):
        raise ValueError("step count exceeds the available rows")
    net = full74.build() if full else common53.model()
    opt = optimizer(net)
    layout = Fused(n, 8192) if full else None
    for i in range(steps):
        j = 1024 + 128 * i
        raw = torch.from_numpy(tr[j : j + n // 8192].reshape(-1).astype(np.int64))
        if mode in ("check", "check-bank", "check-matrix", "check-direct"):
            compare(net, raw, layout, capacity, matrix=matrix)
            gc.collect()
            continue
        for group in opt.param_groups:
            group["lr"] = 5.0e-6 * (i + 1)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        loss, tape = backward(net, raw, layout, mode != "base", capacity, matrix=matrix)
        grad = (
            opt.clip_grad_norm_fused_(1.0)
            if mode != "base"
            else torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        )
        opt.step()
        torch.npu.synchronize()
        secs = time.perf_counter() - start
        extras = {}
        if use_bank:
            stats = getattr(tape, "stats", {})
            extras = {
                "direct_codes": getattr(tape, "direct_codes", False),
                "bank_limit_mib": capacity,
                "spill_mib": stats.get("spilled_mib", 0),
                "bank_mib": stats.get("device_bank_mib", 0),
                "host_checkpoint_mib": getattr(tape, "checkpoint_bytes", 0) / 2**20,
                "host_wait_s": stats.get("wait", 0),
                "host_merge_s": stats.get("merge", 0),
                "host_gather_s": stats.get("gather", 0),
            }
        print(
            json.dumps(
                {
                    **extras,
                    "card": card,
                    "arm": arm,
                    "mode": mode,
                    "step": i,
                    "n": n,
                    "secs": secs,
                    "peak_mib": torch.npu.max_memory_allocated() / 2**20,
                    "host_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / 1024,
                    "host_history_mib": getattr(tape, "host_bytes", 0) / 2**20,
                    "loss": float(loss),
                    "norm": float(grad),
                    "digest": hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
                },
                allow_nan=False,
            ),
            flush=True,
        )
        del tape, loss


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        int(sys.argv[4]),
        int(sys.argv[5]),
        *map(int, sys.argv[6:]),
    )
