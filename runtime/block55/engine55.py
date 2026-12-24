"""Training path for continuous-residual U4 with selective rematerialization and DMA pages."""

import engine54
from direct55 import direct
from mask55 import setting
from rebuild55 import patch
from hot55 import compact_hot

PAGED = ("fgctmvpd", 0, 16384, 640, 192, 4)
BALANCED = ("fgctmvqhpdbn", 0, 16384, 640, 256, 4)
REBUILD = ("fgctmvqhn", 0, 1048576, 640, 256, 4)
RAM_GRAPH = ("fgctmhzpb", 0, 1, 1024, 256, 4)


def backward_stream(net, raw, chunk=32768, policy=BALANCED, last_only=False):
    """Accumulate one sequence gradient. The caller clips and updates once.
    For a CPU int64 stream, one activated identity U4 pair per process.
    RAM_GRAPH is an experimental high-host-memory comparison.
    """
    style = policy[0]
    if "z" in style:
        import torch

        if (
            net.explore
            or raw.ndim != 1
            or raw.device.type != "cpu"
            or raw.dtype != torch.long
            or not 0 < len(raw) <= 2**24
        ):
            raise ValueError("RAM graph requires a CPU int64 vector and final routing")
        from chain55 import run

        return run(net, raw, chunk, policy, last_only)
    if "q" in style and not ("f" in style and "g" in style):
        raise ValueError("projection replay needs f and g")
    with (
        engine54._lock,
        setting(style),
        direct(style),
        patch(style),
        compact_hot(style),
    ):
        return engine54.backward_stream(net, raw, chunk, policy, last_only)
