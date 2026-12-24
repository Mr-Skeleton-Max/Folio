"""DMA-friendly CPU tape. Complete each tile's transfers before recycling staging."""

import torch
import numpy as np
from tape53 import Tape
from host53 import accumulate


class PinnedTape(Tape):
    replay = True

    def __init__(self, raw, chunk):
        super().__init__(raw, chunk)
        self.offsets = np.full(self.length, -1, np.int32)

    def put(self, key, x, tail=False):
        if self.s + self.n == self.length:
            return
        key = (self.block, key)
        x = x.reshape(len(x), -1)
        m = len(x)
        assert m == self.n or tail
        offset = (self.s // self.n) * m
        if key not in self.states:
            shape = ((self.length // self.n - 1) * m, x.shape[1])
            self.states[key] = (
                torch.empty(shape, dtype=x.dtype, pin_memory=True),
                torch.zeros(shape, dtype=x.dtype, pin_memory=True),
                m,
            )
        buf, d, _ = self.states[key]
        if not self.reverse:
            buf[offset : offset + m].copy_(x.detach(), non_blocking=True)
            self.sent += x.numel() * x.element_size()
        elif x.requires_grad:
            g = d[offset : offset + m].to(x.device, non_blocking=True)
            self.outputs.append((x, g))
            self.received += g.numel() * g.element_size()

    def get(self, key, indices=None):
        bank, grad, m = self.states[self.block, key]
        if indices is None:
            off = (self.s // self.n - 1) * m
            assert off >= 0
            sel = slice(off, off + m)
            src = bank[sel]
        else:
            assert m == self.n and (indices < self.s).all() and (indices >= 0).all()
            sel = torch.from_numpy(indices)
            src = torch.empty(
                (len(sel), bank.shape[1]), dtype=bank.dtype, pin_memory=True
            )
            torch.index_select(bank, 0, sel, out=src)
        y = src.to(self.tau.device, non_blocking=True)
        self.received += y.numel() * y.element_size()
        if torch.is_grad_enabled():
            y.requires_grad_(True)
            self.inputs.append((y, grad, sel, key))
        return y

    def back(self, loss, scale):
        torch.autograd.backward(
            [loss] + [x for x, _ in self.outputs],
            [torch.full_like(loss, scale)] + [g for _, g in self.outputs],
        )
        pending = []
        for y, d, sel, key in self.inputs:
            if y.grad is None:
                continue
            cpu = torch.empty(y.shape, dtype=y.dtype, pin_memory=True)
            cpu.copy_(y.grad, non_blocking=True)
            pending.append((cpu, d, sel, key))
            self.sent += cpu.numel() * cpu.element_size()
        self.inputs.clear()
        self.outputs.clear()
        self.common.clear()
        torch.npu.current_stream().synchronize()
        for cpu, d, sel, key in pending:
            if isinstance(sel, slice):
                d[sel].add_(cpu)
            else:
                accumulate(d, sel, cpu)
            if key == "read":
                self.cross += float(cpu.float().square().sum())


class Pipeline(PinnedTape):
    """Defer appending gradients until the preceding tile has begun recomputation."""

    fast = True

    def __init__(self, raw, chunk):
        from concurrent.futures import ThreadPoolExecutor

        super().__init__(raw, chunk)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.wait = None

    def put(self, key, x, tail=False):
        if not self.reverse:
            return super().put(key, x, tail)
        if x.requires_grad:
            _, d, m = self.states[self.block, key]
            off = (self.s // self.n) * m
            self.outputs.append((x.reshape(m, -1), d[off : off + m]))

    def merge(self, batch):
        for cpu, d, sel, key in batch:
            if isinstance(sel, slice):
                d[sel].add_(cpu)
            else:
                accumulate(d, sel, cpu)

    def back(self, loss, scale):
        if self.wait is not None:
            self.wait.result()
        gs = [g.to(x.device, non_blocking=True) for x, g in self.outputs]
        self.received += sum(g.numel() * g.element_size() for g in gs)
        torch.autograd.backward(
            [loss] + [x for x, _ in self.outputs], [torch.full_like(loss, scale)] + gs
        )
        pending = []
        for y, d, sel, key in self.inputs:
            if y.grad is None:
                continue
            cpu = torch.empty(y.shape, dtype=y.dtype, pin_memory=True)
            cpu.copy_(y.grad, non_blocking=True)
            pending.append((cpu, d, sel, key))
            self.sent += cpu.numel() * cpu.element_size()
        self.inputs.clear()
        self.outputs.clear()
        self.common.clear()
        torch.npu.current_stream().synchronize()
        if pending:
            self.wait = self.worker.submit(self.merge, pending)
        if not self.s:
            self.worker.shutdown()
