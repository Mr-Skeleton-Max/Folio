"""Out-of-core adjoint tape for one causal stream. No NPU references survive a tile."""

import ctypes as C
from pathlib import Path
from functools import lru_cache
import torch
import numpy as np


@lru_cache(None)
def ordinal():
    f = C.CDLL(str(Path(__file__).with_name("libordinal.so"))).ordinal
    f.argtypes = [C.c_void_p] * 3 + [C.c_int] * 2
    f.restype = C.c_int
    return f


@lru_cache(None)
def linked_ordinal():
    lib = C.CDLL(str(Path(__file__).with_name("libordinal.so")))
    f = lib.linked_ordinal
    f.argtypes = [C.c_void_p] * 3 + [C.c_int] * 2
    f.restype = C.c_int
    return f


class Tape:
    def __init__(self, raw, chunk):
        assert raw.ndim == 1 and len(raw) % chunk == 0 and chunk % 512 == 0
        self.raw = raw.long().cpu()
        self.length = len(raw)
        self.n = chunk
        self.states = {}
        self.inputs = []
        self.outputs = []
        self.data = {}
        self.sent = 0
        self.received = 0
        self.cross = 0
        self.addresses = {}
        self.queue = {}
        self.routes = {}
        self.slots = {}
        self.redraw = 0
        self.rerank = 0
        # The next-use index is equivalent to maintaining an expiry queue.
        # It only masks a key after its replacement has already been observed.
        from host53 import lifetimes

        self.prev, self.ends = lifetimes(self.raw)
        self.live = {}
        alive = np.empty(0, np.int64)
        for s in range(0, len(raw), chunk):
            self.live[s] = alive
            full = np.concatenate((alive, np.arange(s, s + chunk)))
            alive = full[self.ends[full] >= s + chunk]
        self.tcp = 0

    def upload(self, x):
        """Pageable host transfers can drain the NPU queue even with non_blocking."""
        if getattr(self, "matrix_replay", False) == "direct":
            x = x.pin_memory()
        return x.to(self.tau.device, non_blocking=True)

    def begin(self, s, reverse):
        self.s = s
        self.reverse = reverse
        self.inputs = []
        self.outputs = []
        self.common = {}

    def put(self, key, x, tail=False):
        key = (self.block, key)
        x = x.reshape(x.shape[0], -1)
        m = len(x)
        assert m == self.n or tail
        offset = (self.s // self.n) * m
        if key not in self.states:
            shape = (self.length // self.n * m, x.shape[1])
            self.states[key] = (
                torch.empty(shape, dtype=x.dtype),
                torch.zeros(shape, dtype=x.dtype),
                m,
            )
        buf, d, _ = self.states[key]
        if not self.reverse:
            buf[offset : offset + m].copy_(x.detach())
            self.sent += x.numel() * x.element_size()
        elif self.s + self.n < self.length and x.requires_grad:
            g = d[offset : offset + m].npu()
            self.outputs.append((x, g))
            self.received += g.numel() * g.element_size()

    def get(self, key, indices=None):
        bank, grad, m = self.states[self.block, key]
        if indices is None:
            off = (self.s // self.n - 1) * m
            assert off >= 0
            indices = np.arange(off, off + m)
        else:
            assert m == self.n and (indices < self.s).all() and (indices >= 0).all()
        sel = torch.from_numpy(indices)
        y = bank.index_select(0, sel).npu()
        self.received += y.numel() * y.element_size()
        if torch.is_grad_enabled():
            y.requires_grad_(True)
            self.inputs.append((y, grad, sel, key))
        return y

    def candidates(self, wr):
        name = self.block
        if name not in self.addresses:
            self.addresses[name] = np.empty((self.length, 3), np.int32)
            self.queue[name] = np.zeros(81920 * 49 + 16384 * 17, np.int32)
        table = self.addresses[name]
        s = self.s
        rows = (
            wr.detach().int().cpu().numpy().reshape(self.n, 3)
            if wr is not None
            else None
        )
        if self.reverse:
            if rows is not None:
                self.redraw += int(np.count_nonzero(rows != table[s : s + self.n]))
        else:
            table[s : s + self.n] = rows
            out = np.empty((self.n, 64), np.int32)
            code = ordinal()(
                table.ctypes.data,
                self.queue[name].ctypes.data,
                out.ctypes.data,
                s,
                self.n,
            )
            assert (
                code == 0
                and ((out < 0) | (out < np.arange(s, s + self.n)[:, None] - 65)).all()
            )
            self.data[name, s] = out
        ids = self.data[name, s]
        if hasattr(self, "offsets"):
            from host53 import compact

            local, old = compact(ids, self.offsets, s, self.n)
            return (
                torch.from_numpy(ids)
                .to(self.tau.device, non_blocking=True)
                .long()[None],
                torch.from_numpy(local)
                .to(self.tau.device, non_blocking=True)
                .float()[None],
                old,
            )
        valid = (ids >= 0) & (ids < s)
        old, remap = np.unique(ids[valid].astype(np.int64), return_inverse=True)
        local = np.where(ids >= 0, ids - s, -1)
        local[valid] = self.n + remap
        return (
            torch.from_numpy(ids).long().to(self.tau.device, non_blocking=True)[None],
            torch.from_numpy(local)
            .float()
            .to(self.tau.device, non_blocking=True)[None],
            old,
        )

    def back(self, loss, scale):
        torch.autograd.backward(
            [loss] + [x for x, _ in self.outputs],
            [torch.full_like(loss, scale)] + [g for _, g in self.outputs],
        )
        for y, d, sel, key in self.inputs:
            if y.grad is not None:
                cpu = y.grad.cpu()
                d.index_add_(0, sel, cpu)
                self.sent += cpu.numel() * cpu.element_size()
                if key == "read":
                    self.cross += float(cpu.float().square().sum())
        self.inputs.clear()
        self.outputs.clear()
        self.common.clear()

    @property
    def host_bytes(self):
        total = sum(
            x.numel() * x.element_size() + g.numel() * g.element_size()
            for x, g, _ in self.states.values()
        )
        return (
            total
            + sum(
                x.nbytes
                for d in (
                    self.queue,
                    self.data,
                    self.addresses,
                    self.live,
                    self.routes,
                    self.slots,
                )
                for x in d.values()
            )
            + self.prev.nbytes
            + self.ends.nbytes
            + self.raw.numel() * 8
        )
