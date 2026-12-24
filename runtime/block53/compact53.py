"""Exact frontier retention for CPU training. Only across-tile producers need a slot."""

import torch
import numpy as np
from async53 import Pipeline


class Frontier(Pipeline):
    def __init__(self, raw, chunk):
        super().__init__(raw, chunk)
        self.map = np.full(self.length, -1, np.int64)
        self.active = {}
        self.total_live = 0
        for s in range(0, self.length - chunk, chunk):
            # At a seam, retain a position if it is still the latest for its
            # token or its 64-token minimum lifetime has not yet elapsed.
            take = np.flatnonzero(self.ends[s : s + chunk] >= s + chunk)
            self.active[s] = (take, self.total_live)
            self.map[s + take] = self.total_live + np.arange(len(take))
            self.total_live += len(take)

    @property
    def host_bytes(self):
        return (
            super().host_bytes
            + self.map.nbytes
            + self.offsets.nbytes
            + sum(t.nbytes for t, _ in self.active.values())
        )

    def put(self, key, x, tail=False):
        if self.s + self.n == self.length:
            return
        if key not in ("state", 1, "code"):
            return super().put(key, x, tail)
        x = x.reshape(self.n, -1)
        compact = key != "code"
        if compact:
            take, start = self.active[self.s]
            if "take" not in self.common:
                self.common["take"] = torch.from_numpy(take).to(
                    x.device, non_blocking=True
                )
            x = x.index_select(0, self.common["take"])
        else:
            start = self.s
        name = self.block, key
        if name not in self.states:
            rows = self.total_live if compact else self.length - self.n
            shape = rows, x.shape[1]
            self.states[name] = (
                torch.empty(
                    shape, dtype=x.dtype if compact else torch.int8, pin_memory=True
                ),
                torch.zeros(shape, dtype=x.dtype, pin_memory=True),
                self.n,
            )
        bank, d, _ = self.states[name]
        if not self.reverse:
            # These coordinates have already gone through the model's exact
            # 1/256 quantizer. No other activation or adjoint is requantized.
            data = x.detach() if compact else (x.detach() * 256).round().to(torch.int8)
            bank[start : start + len(x)].copy_(data, non_blocking=True)
            self.sent += data.numel() * data.element_size()
        else:
            self.outputs.append((x, d[start : start + len(x)]))

    def get(self, key, indices=None):
        if key in ("state", 1):
            indices = self.map[indices]
            assert (indices >= 0).all()
        if key != "code":
            return super().get(key, indices)
        bank, d, _ = self.states[self.block, key]
        sel = torch.from_numpy(indices)
        src = torch.empty((len(sel), bank.shape[1]), dtype=bank.dtype, pin_memory=True)
        torch.index_select(bank, 0, sel, out=src)
        y = src.to(self.tau.device, non_blocking=True).float() / 256
        self.received += src.numel() * src.element_size()
        if torch.is_grad_enabled():
            y.requires_grad_(True)
            self.inputs.append((y, d, sel, key))
        return y
