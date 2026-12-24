"""One complete gradient on the continuous-residual model; same loss and optimizer boundary as Block56."""

from contextlib import contextmanager
import torch
import engine56, engine54, storage54, overlap
from engine55 import BALANCED
import vector57, scatter57, read57, layout57

LONG = (*BALANCED[:-1], 1)


class Scores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, ids, tape):
        tag = tape.s
        if tape.reverse:
            ctx.save_for_backward((table * 256).round().to(torch.int8), ids)
            cached = tape.scores.pop(tag)
            tape.received += cached.nbytes
            return cached.to(table.device, non_blocking=True)
        # No output graph survives the chronological prefix sweep.
        out = storage54.SavedMatch.forward(ctx, table, ids)
        cached = torch.empty(out.shape, dtype=out.dtype, pin_memory=True)
        cached.copy_(out, non_blocking=True)
        tape.sent += cached.nbytes
        if not hasattr(tape, "scores"):
            tape.scores = {}
            tape.score_bytes = 0
        tape.scores[tag] = cached
        tape.score_bytes += cached.nbytes
        return out

    @staticmethod
    def backward(ctx, g):
        return (*vector57.backward(ctx, g), None)


@contextmanager
def scoring(cache):
    original = overlap.defer
    old = storage54.SavedMatch.backward

    def defer(tape, *args):
        if tape.block or tape.s >= getattr(tape, "cut", 0):
            return original(tape, *args)
        saved = overlap.Match

        class Stored:
            @staticmethod
            def apply(table, ids):
                return Scores.apply(table, ids, tape)

        try:
            overlap.Match = Stored
            return original(tape, *args)
        finally:
            overlap.Match = saved

    try:
        if cache:
            overlap.defer = defer
        storage54.SavedMatch.backward = staticmethod(vector57.backward)
        yield
    finally:
        overlap.defer = original
        storage54.SavedMatch.backward = staticmethod(old)


def backward_stream(net, x, c=32768, policy=LONG, last_only=False, mode="fast"):
    if mode == "flow":
        return engine56.backward_stream(net, x, c, policy, last_only, "flow")
    if mode not in (
        "vector",
        "cache",
        "fused",
        "stored",
        "reader",
        "fast",
        "fullcache",
    ):
        raise ValueError(mode)
    with (
        engine54._lock,
        layout57.compiled(mode in ("fast", "fullcache")),
        scoring(mode in ("cache", "stored", "reader", "fullcache")),
        scatter57.fused(mode in ("fused", "stored", "reader", "fast", "fullcache")),
        read57.replay(mode in ("reader", "fullcache")),
    ):
        loss, tape = engine56.backward_stream(net, x, c, policy, last_only, "flow")
        if hasattr(tape, "scores"):
            assert not tape.scores
            tape.stats["score_gib"] = tape.score_bytes / 2**30
        if hasattr(tape, "saved_read"):
            assert not tape.saved_read
            tape.stats["reader_gib"] = tape.read_bytes / 2**30
        if hasattr(tape, "plans"):
            assert not tape.plans
            tape.stats.update(
                layout_gib=tape.plan_bytes / 2**30, layout_wait=tape.plan_wait
            )
            if hasattr(tape, "window"):
                del tape.window
        return loss, tape
