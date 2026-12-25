"""Bounded reverse pass for the continuous residual U4 model."""

import time
import torch
import engine54, engine55
from rows56 import rows


class Parallel(engine54.Tiered):
    workers = 6
    gather = True
    async_send = False

    def __init__(self, *args):
        super().__init__(*args)
        self.merged = 0.0
        self.waited = 0.0
        self.gathered = 0.0

    def merge(self, batch):
        start = time.perf_counter()
        for cpu, d, sel, key in batch:
            if isinstance(sel, slice):
                d[sel].add_(cpu)
            else:
                rows(d, sel, cpu, self.workers, True)
        self.merged += time.perf_counter() - start

    def back(self, loss, scale):
        if self.wait:
            start = time.perf_counter()
            self.wait.result()
            self.waited += time.perf_counter() - start
        if self.async_send:
            from async56 import send

            return send(self, loss, scale)
        return super().back(loss, scale)

    def get(self, key, indices=None):
        if self.s > self.cut or indices is None or not self.gather:
            return super().get(key, indices)
        if key in ("state", 1):
            indices = self.map[indices]
        bank, d, _ = self.states[self.block, key]
        ids = torch.from_numpy(indices)
        t = time.perf_counter()
        src = torch.empty((len(ids), bank.shape[1]), dtype=bank.dtype, pin_memory=True)
        rows(bank, ids, src, self.workers)
        self.gathered += time.perf_counter() - t
        y = src.to(self.tau.device, non_blocking=True)
        self.received += src.numel() * src.element_size()
        if key == "code":
            y = y.float() / 256
        if torch.is_grad_enabled():
            y.requires_grad_(True)
            self.inputs.append((y, d, ids, key))
        return y


def backward_stream(
    net, x, c, policy=engine55.BALANCED, last_only=False, mode="parallel"
):
    from reuse56 import reuse
    from split56 import split

    if mode not in (
        "base",
        "merge",
        "parallel",
        "plan",
        "reuse",
        "split",
        "both",
        "late",
        "flow",
    ):
        raise ValueError(mode)
    with (
        engine54._lock,
        reuse(mode in ("reuse", "both", "late", "flow")),
        split(mode in ("split", "both", "late", "flow")),
    ):
        prior = engine54.Tiered
        try:
            if mode != "base":
                from plan56 import Prefetch

                bank_bytes = getattr(net, "replay_bank_bytes", None)
                if mode == "flow" and bank_bytes is not None:
                    from kernels.ascend.train.stream_bank import Cached as Prefetch

                class Plan(
                    *(
                        (Prefetch, Parallel)
                        if mode in ("plan", "reuse", "split", "both", "late", "flow")
                        else (Parallel,)
                    )
                ):
                    limit = bank_bytes
                    direct_codes = getattr(net, "matrix_replay", False) == "direct"
                    gather = mode != "merge"
                    late = mode in ("late", "flow")
                    async_send = mode == "flow"

                engine54.Tiered = Plan
            result, tape = engine55.backward_stream(net, x, c, policy, last_only)
            if hasattr(tape, "bridges"):
                assert not tape.bridges
                tape.stats.update(bridge_gib=tape.bridge_size / 2**30)
            if hasattr(tape, "saved_attention"):
                assert not tape.saved_attention
                tape.stats.update(cache_gib=tape.saved_size / 2**30)
            if isinstance(tape, Parallel):
                tape.stats.update(
                    merge=tape.merged, wait=tape.waited, gather=tape.gathered
                )
            return result, tape
        finally:
            engine54.Tiered = prior
