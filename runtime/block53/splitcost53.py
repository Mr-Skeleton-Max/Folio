"""Separate recomputation from RAM transfers. Keep all discrete routing on the same CPU path."""

import sys
import torch
from stack import setup
from task import corpus
from compact53 import Frontier
from matched53 import test


class DeviceFrontier(Frontier):
    """Mirror Frontier, including its compact layout, but keep the activation/gradient pairs in HBM."""

    def put(self, key, x, tail=False):
        if self.s + self.n == self.length:
            return
        compact = key in ("state", 1)
        m = len(x)
        x = x.reshape(m, -1)
        assert m == self.n or tail
        if compact:
            take, start = self.active[self.s]
            if "take" not in self.common:
                self.common["take"] = torch.from_numpy(take).to(
                    x.device, non_blocking=True
                )
            x = x.index_select(0, self.common["take"])
            rows = self.total_live
        else:
            start = self.s // self.n * m
            rows = (self.length // self.n - 1) * m
        name = self.block, key
        if name not in self.states:
            shape = (rows, x.shape[1])
            self.states[name] = (
                torch.empty(
                    shape,
                    device=x.device,
                    dtype=torch.int8 if key == "code" else x.dtype,
                ),
                x.new_zeros(shape),
                m,
            )
        bank, d, _ = self.states[name]
        if not self.reverse:
            value = (
                (x.detach() * 256).round().to(torch.int8)
                if key == "code"
                else x.detach()
            )
            bank[start : start + len(x)].copy_(value)
        elif x.requires_grad:
            self.outputs.append((x, d[start : start + len(x)]))

    def get(self, key, indices=None):
        bank, d, m = self.states[self.block, key]
        if indices is None:
            off = (self.s // self.n - 1) * m
            sel = slice(off, off + m)
            y = bank[sel]
        else:
            if key in ("state", 1):
                indices = self.map[indices]
                assert (indices >= 0).all()
            sel = torch.from_numpy(indices).to(bank.device, non_blocking=True)
            y = bank.index_select(0, sel)
        if key == "code":
            y = y.float() / 256
        if torch.is_grad_enabled():
            y = y.detach().requires_grad_(True)
            self.inputs.append((y, d, sel, key))
        return y

    def back(self, loss, scale):
        torch.autograd.backward(
            [loss] + [x for x, _ in self.outputs],
            [torch.full_like(loss, scale)] + [g for _, g in self.outputs],
        )
        with torch.no_grad():
            for y, d, sel, key in self.inputs:
                if y.grad is None:
                    continue
                if isinstance(sel, slice):
                    d[sel].add_(y.grad)
                else:
                    d.index_add_(0, sel, y.grad)
        self.inputs.clear()
        self.outputs.clear()
        self.common.clear()
        torch.npu.current_stream().synchronize()
        if not self.s:
            self.worker.shutdown()


if __name__ == "__main__":
    setup(int(sys.argv[1]))
    tr = corpus("../train")
    t, c, n = map(int, sys.argv[2].split("/"))
    ref = test(tr, "resident", t, c, n, None)
    for name, storage in [
        ("device", DeviceFrontier),
        ("frontier", Frontier),
        ("frontier", Frontier),
        ("device", DeviceFrontier),
    ]:
        test(tr, name, t, c, n, ref, storage)
