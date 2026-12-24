"""Independent per-tile autograd graphs on RAM, linked by exact CPU adjoints."""

import torch
from compact53 import Frontier
from ooc53 import segment
from engine53 import training_head
from advanced import schedule, scope
from overlap import execute
from storage54 import compact
from mask55 import setting
from hot55 import compact_hot
import engine54


class Send(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, grad):
        ctx.grad = grad
        ctx.device = x.device
        return x.new_empty(0)

    @staticmethod
    def backward(ctx, empty):
        return ctx.grad.to(ctx.device, non_blocking=True), None


class Take(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, y, store, sel, pending):
        ctx.info = (store, sel, pending)
        return y

    @staticmethod
    def backward(ctx, g):
        store, sel, pending = ctx.info
        cpu = torch.empty(g.shape, dtype=g.dtype, pin_memory=True)
        cpu.copy_(g, non_blocking=True)
        pending.append((cpu, store, sel, None))
        return (None,) * 5


class Chain(Frontier):
    def __init__(self, x, c):
        super().__init__(x, c)
        self.tau = (64.0 * 8.0 ** (torch.arange(4) / 3.0)).npu()
        self.anchor = torch.zeros((), device=self.tau.device, requires_grad=True)
        self.pending = []

    def put(self, key, x, tail=False):
        super().put(key, x, tail)
        if self.s + self.n == self.length or not x.requires_grad:
            return
        _, d, m = self.states[self.block, key]
        if key in ("state", 1):
            active, off = self.active[self.s]
            z = x.reshape(self.n, -1).index_select(0, self.common["take"])
        else:
            off = self.s // self.n * m
            z = x.reshape(m, -1)
        self.outputs.append(Send.apply(z, d[off : off + len(z)]))

    def get(self, key, indices=None):
        y = super().get(key, indices)
        _, d, sel, _ = self.inputs.pop()
        return Take.apply(self.anchor, y.detach(), d, sel, self.pending)


def run(net, x, c, policy, last_only=False):
    style, keep, minimum, look, flush, width = policy
    assert not keep and "q" not in style and "v" not in style
    assert len(x) % c == 0 and c % 512 == 0 and 512 <= c <= 65536 and len(x) <= 2**24
    with (
        engine54._lock,
        setting(style),
        compact_hot(style),
        training_head(net, True),
        execute(),
        compact(net, style),
    ):
        tape = Chain(x, c)
        bus = engine54.Stage(look, minimum, flush, 0)
        bus.key = ("chain55", len(x), c, policy, last_only)
        tape.bus = bus
        graphs = []
        checkpoints = []
        try:
            for s in range(0, len(x), c):
                with (
                    scope(net, style),
                    torch.autograd.graph.saved_tensors_hooks(bus.pack, bus.unpack),
                ):
                    z, scale = segment(tape, net, s, False, last_only)
                graphs.append((z * scale, tape.outputs, tape.pending))
                tape.pending = []
                bus.submit()
                tape.common.clear()
                torch.npu.current_stream().synchronize()
                checkpoints.append(round(torch.npu.memory_allocated() / 2**20))
            del z
            bus.begin()
            bus.fill()
            total = 0.0
            while graphs:
                z, outputs, pending = graphs.pop()
                torch.autograd.backward(
                    [z] + outputs, [None] + [torch.empty_like(o) for o in outputs]
                )
                torch.npu.current_stream().synchronize()
                tape.merge(pending)
                tape.sent += sum(a.numel() * a.element_size() for a, *_ in pending)
                total += float(z)
                del z, outputs, pending
            bus.finish()
            torch.npu.synchronize()
            if len(schedule) > 32:
                schedule.clear()
            schedule[bus.key] = bus.actual
            tape.stats = dict(
                spilled_mib=bus.sizes / 2**20,
                reused=bus.hits,
                miss=bus.misses,
                prefix=0,
                tiles_mib=checkpoints,
            )
            del tape.bus
            return total, tape
        finally:
            torch.npu.synchronize()
            tape.worker.shutdown()
