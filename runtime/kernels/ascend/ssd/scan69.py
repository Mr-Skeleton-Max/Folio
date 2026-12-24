"""Preserve the doubling order of the original parallel scans, including the learned gate."""

from functools import lru_cache
from pathlib import Path
import ctypes as C
import numpy as np
import torch
from torch.nn import functional as F
from fusion35 import launch
from memory69 import state_op
from prefill69 import disk_engine as make


@lru_cache(None)
def kernel():
    f = C.CDLL(str(Path(__file__).with_name("libscan69.so"))).aclrtlaunch_scan69
    ref = state_op()
    f.argtypes, f.restype = ref.argtypes, ref.restype
    return f


def schedule(starts, sizes, n, bands):
    # Up to 12,288 floats per local array, even for 512 copies of one token.
    splits = np.where(sizes <= 128, 1, np.where(sizes <= 256, 2, 4))
    counts = splits * bands
    idx = np.repeat(np.arange(len(starts)), counts)
    rank = np.arange(len(idx)) - np.repeat(counts.cumsum() - counts, counts)
    m = np.zeros((len(idx), 8), np.int32)
    m[:, 2] = 96 // splits[idx]
    m[:, 0] = starts[idx] * (96 * bands) + rank * m[:, 2]
    m[:, 1] = sizes[idx]
    m[:, 3] = n * 96 * bands
    return torch.from_numpy(m).view(torch.float32)


def scan(header, a, b, init):
    device = b.device
    x = torch.cat(
        (
            header.flatten().to(device, non_blocking=True),
            a.expand_as(b).reshape(-1),
            b.flatten(),
        )
    )
    out = torch.empty_like(b)
    launch(kernel(), x, init, out, len(header), b.shape[1] * 96)
    return out


class ScanView:
    def __init__(self, stream):
        self.inner = stream.model
        kernel()

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def streaming(self, ids, hist, state):
        if len(ids) == 1:
            return self.inner.streaming(ids, hist, state)
        layer = self.inner.net.layers[0]
        n = len(ids)
        assert n <= 512 and hist.dtype == torch.float32 and hist.shape == (1, n, 96)
        order = np.argsort(ids.numpy(), kind="stable")
        tokens = ids.numpy()[order]
        starts = np.r_[0, 1 + np.flatnonzero(tokens[1:] != tokens[:-1])]
        sizes = np.diff(np.r_[starts, n])
        prev = np.arange(n) - 1
        prev[starts] = n + starts
        meta = np.stack([order, order.argsort(), tokens, prev]).astype(np.int64)
        order, undo, tokens, prev = torch.from_numpy(meta).to(hist.device).unbind()
        last = torch.from_numpy(starts + sizes - 1).to(hist.device)
        idx = tokens.index_select(0, last)
        v = hist.view(n, 96).index_select(0, order)

        def update(i, r):
            b = state[i].index_select(0, tokens)
            tail = scan(
                schedule(starts, sizes, n, b.shape[1]), 1 - r, r * v[:, None], b
            )
            before = torch.cat((tail, b)).index_select(0, prev)
            state[i].index_copy_(0, idx, tail.index_select(0, last))
            return before

        matrix = update(0, layer.rate())
        trace = update(1, layer.write(v, matrix))
        return F.normalize(
            trace[:, 0].index_select(0, undo).view_as(hist), dim=-1, eps=1e-5
        )


def disk_engine(net, tmp, *, native=True):
    e = make(net, tmp, native=native, state=False)
    try:
        for u in (e.a, e.b):
            u.model = ScanView(u)
        return e
    except Exception:
        e.close()
        raise
