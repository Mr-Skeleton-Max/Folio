import torch
from native import Native, batch
import advanced
from audit53 import ResidentTape


class CompactGraph(ResidentTape):
    def put(self, key, x, tail=False):
        if self.s + self.n == self.length:
            return
        return super().put(key, x.clone() if tail else x, tail)


class Ordered(Native):
    def begin(self):
        super().begin()
        if self.key in advanced.schedule:
            order = advanced.schedule[self.key]
            if self.orders and order and max(order) < len(self.orders):
                known = set(order)
                self.queue = [self.orders[i] for i in order] + [
                    r for i, r in enumerate(self.orders) if i not in known
                ]

    def fill(self):
        need = []
        while self.i < len(self.queue) and self.loaded < self.look:
            r = self.queue[self.i]
            self.i += 1
            if r.data is None and r.reqs:
                need.append(r)
                self.loaded += r.n
        if not need:
            return
        with torch.npu.stream(self.recv):
            for r in need:
                r.data = torch.empty(r.host.shape, dtype=r.host.dtype, device=r.device)
            batch([(r.data, r.host, r.n) for r in need], 0)
            event = self.recv.record_event()
            for r in need:
                r.event = event


def sweep(net, x, c, mode):
    if mode.startswith("xz"):
        from rollout import tune

        return tune(net, x, c, mode)
    save = advanced.Bus, advanced.ResidentTape
    advanced.Bus, advanced.ResidentTape = Ordered, CompactGraph
    try:
        return advanced.test(net, x, c, mode)
    finally:
        advanced.Bus, advanced.ResidentTape = save
