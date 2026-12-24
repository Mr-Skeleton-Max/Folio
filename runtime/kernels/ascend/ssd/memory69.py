"""Per-stream view of an inference model with fused, causal Times updates."""

import ctypes as C
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fusion35 import launch, library


@lru_cache(None)
def state_op():
    proto = library().aclrtlaunch_align35_forward
    f = C.CDLL(str(Path(__file__).with_name("libledger69.so"))).aclrtlaunch_times69
    f.argtypes = proto.argtypes
    f.restype = proto.restype
    return f


def groups(ids):
    a = ids.numpy()
    n = len(a)
    order = np.argsort(a, kind="stable")
    ordered = a[order]
    starts = np.r_[0, 1 + np.flatnonzero(ordered[1:] != ordered[:-1])]
    sizes = np.diff(np.r_[starts, n])
    by_size = np.argsort(-sizes, kind="stable")
    meta = np.zeros((4, n), np.int32)
    count = len(starts)
    meta[0, :count] = ordered[starts[by_size]]
    meta[1, :count] = starts[by_size]
    meta[2, :count] = sizes[by_size]
    meta[3] = order
    return torch.from_numpy(meta).view(torch.float32), count


class StateView:
    def __init__(self, stream):
        self.inner = stream.model
        self.mem = stream.shallow
        self.op = state_op()

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def streaming(self, ids, hist, state):
        if len(ids) == 1:
            return self.inner.streaming(ids, hist, state)
        n = len(ids)
        assert (
            0 < n <= 512
            and n % 64 == 0
            and hist.shape == (1, n, 96)
            and hist.dtype == torch.float32
        )
        assert state is self.mem.matrix and ids.device.type == "cpu"
        meta, count = groups(ids)
        inp = torch.cat(
            (
                self.mem.params,
                meta.flatten().to(hist.device, non_blocking=True),
                hist.flatten(),
            )
        )
        out = hist.new_empty(hist.shape)
        launch(self.op, inp, self.mem.raw, out, count, n)
        return out
