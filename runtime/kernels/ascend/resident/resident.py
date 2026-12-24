"""Device-owned U4 index with 48 local and 16 history records per address."""

import ctypes as C
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from fusion35 import launch
from memory69 import state_op
import regions


@lru_cache(None)
def kernels():
    folder = Path(__file__).resolve().parent
    lib = C.CDLL(str(folder / "libledger70.so"))
    rank = C.CDLL(str(folder.parent / "ssd/librank69.so")).aclrtlaunch_rank69
    ref = state_op()
    ops = (
        lib.aclrtlaunch_prepare70,
        lib.aclrtlaunch_gather70,
        lib.aclrtlaunch_publish70,
        rank,
    )
    for op in ops:
        op.argtypes, op.restype = ref.argtypes, ref.restype
    return ops


class Directory:
    def __init__(self, store, dev):
        assert tuple(store.widths) == (81920,) * 3 and store.dynamic
        self.prepare, self.gather, self.publish, self.rank = kernels()
        self.table = torch.zeros(2**28 + 8 * 98304, device=dev, dtype=torch.float32)
        self.pending = torch.zeros(1024 * 72, device=dev, dtype=torch.float32)
        self.coeff = torch.from_numpy(regions._COEFF.copy()).view(torch.float32).to(dev)
        self.weight = torch.from_numpy(np.pad(store.weights69, (0, 3))).to(dev)
        self.t = 0

    def route(self, t, x, query=True, inspect=False):
        n = len(x)
        assert (
            n <= 512
            and n > 0
            and t == self.t
            and x.shape == (n, 480)
            and x.device == self.table.device
        )
        if t + n > 2**24:
            raise ValueError("rank69 uses integer-exact FP32 anchors through 2**24")
        launch(self.prepare, x, self.coeff, self.pending, n, t)
        y = None
        if query:
            snap = x.new_empty((n, 4096))
            launch(self.gather, self.pending, self.table, snap, n, t)
            packed = torch.cat((self.weight, x.flatten()))
            y = x.new_empty((n, 8))
            launch(self.rank, snap, packed, y, n, 64)
        if t + n > 66:
            launch(self.publish, self.pending, self.table, self.table, n, t)
        self.t += n
        if inspect:
            return y, snap
        return y
