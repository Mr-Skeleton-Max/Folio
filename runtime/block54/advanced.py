from transport import Traffic
import torch, torch_npu, numpy as np
import time, geometry53
from stack import norm, linear
from audit53 import ResidentTape
from ooc53 import segment
from geometry53 import Rotate
from contextlib import contextmanager


class Rebuild(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, v):
        ctx.save_for_backward(x, w, v)
        return torch.nn.functional.linear(
            torch_npu.npu_swiglu(torch.nn.functional.linear(x, w), dim=-1), v
        )

    @staticmethod
    def backward(ctx, g):
        x, w, v = ctx.saved_tensors
        up = torch.nn.functional.linear(x, w)
        with torch.enable_grad():
            up.requires_grad_(True)
            z = torch_npu.npu_swiglu(up, dim=-1)
            du = torch.autograd.grad(z, up, g @ v)[0]
        dv = g.reshape(-1, g.shape[-1]).T @ z.reshape(-1, z.shape[-1])
        dw = du.reshape(-1, du.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        return du @ w, dw, dv


def feed(self, x, layout):
    b, t, c = x.shape
    q, k, v = (
        linear(norm(x, self.attn), self.qkv).view(b, t, 3, self.h, self.d).unbind(2)
    )
    y = layout.apply(norm(q, self.q), norm(k, self.k), v.contiguous())
    h = x + linear(y.view(b, t, c), self.out)
    return h + Rebuild.apply(
        norm(h, self.ffn), self.gate.weight.bfloat16(), self.down.weight.bfloat16()
    )


def gather(kv, flat, width, right):
    rows = kv.index_select(0, flat).view(-1, width, 4, 128)
    kc, kp, val = rows.split((32, 32, 64), -1)
    return torch.cat((kc, kp * right), -1).view(-1, width, 256), val.contiguous().view(
        -1, width, 256
    )


def groups(self, q, k, v):
    g = self.geom
    tape = self.tape
    n = tape.n
    qc, qp = Rotate.apply(q, g.cs).chunk(2, -1)
    if g.scale is not None:
        qc = qc * g.scale
    qq = torch.cat((qc, qp * g.left), -1).view(-1, 512, 256)
    kv = torch.cat((Rotate.apply(k, g.cs), v), -1).reshape(n, 512)
    tape.put(self.i, kv if self.i == 1 else kv[-64:], tail=self.i != 1)
    if len(g.prev):
        old = tape.get(self.i, g.prev if self.i == 1 else None)
        kv = torch.cat((old, kv), 0)
    kk, vv = gather(kv, g.flat, g.width, g.right)
    t = tape.bus
    if t.active:
        args = (kv, g.flat, g.right)
        t.recipe = {kk.data_ptr(): (0, args), vv.data_ptr(): (1, args)}
    y = torch_npu.npu_fusion_attention(
        qq,
        kk,
        vv,
        4,
        "BSH",
        atten_mask=g.mask,
        scale=0.125,
        keep_prob=1.0,
        sparse_mode=1,
        inner_precise=1,
    )[0]
    t.recipe = {}
    return y.view_as(q)


class Bus(Traffic):
    def __init__(self, look, limit, flush, suffix):
        super().__init__(look, limit, flush)
        self.recipe = {}
        self.active = True
        self.suffix = suffix
        self.tail = None
        self.actual = []
        self.extra = 0

    def pack(self, x):
        if self.recipe and x.data_ptr() in self.recipe:
            which, args = self.recipe[x.data_ptr()]
            self.extra += x.numel() * x.element_size()
            return ("kv", which, tuple(super(Bus, self).pack(v) for v in args))
        if self.tail is not None and self.sizes - self.tail >= self.suffix * 2**20:
            return x.detach()
        return super().pack(x)

    def unpack(self, r):
        if isinstance(r, tuple) and r[0] == "kv":
            kv, flat, right = [self.unpack(x) for x in r[2]]
            w = right.shape[1]
            return gather(kv, flat, w, right)[r[1]]
        if not torch.is_tensor(r) and not getattr(r[0], "used", False):
            self.actual.append(r[0].number)
            r[0].used = True
        return super().unpack(r)

    def begin(self):
        super().begin()
        for i, r in enumerate(self.orders):
            r.number = i
        if self.key in schedule:
            a = schedule[self.key]
            if len(a) == len(self.orders):
                self.queue = [self.orders[i] for i in a]


schedule = {}


@contextmanager
def scope(net, style):
    from types import MethodType

    orig = geometry53.History.apply
    saved = []
    try:
        if "g" in style:
            geometry53.History.apply = groups
        if "f" in style:
            for m in net.lower, net.upper:
                for layer in m.net.layers[1:5]:
                    saved.append((layer, layer.forward))
                    layer.forward = MethodType(feed, layer)
        yield
    finally:
        for layer, fn in saved:
            layer.forward = fn
        geometry53.History.apply = orig


def test(net, x, c, mode):
    flags, *conf = mode.split("_")
    if flags.startswith("r"):
        from optimized import train

        return train(net, x, c, mode)
    look, limit, flush, suffix = map(int, conf)
    tape = ResidentTape(x, c, False)
    tape.offsets = np.full(len(x), -1, np.int32)
    bus = Bus(look, limit, flush, suffix)
    tape.bus = bus
    bus.key = (len(x), c, mode)
    now = time.perf_counter
    start = now()
    loss = 0.0
    with scope(net, flags):
        for s in range(0, len(x), c):
            if s + c == len(x):
                bus.tail = bus.sizes
            with torch.autograd.graph.saved_tensors_hooks(bus.pack, bus.unpack):
                z, a = segment(tape, net, s, False, False)
            loss = loss + z * a
            bus.submit()
        bus.begin()
        bus.fill()
        mid = now()
        loss.backward()
        bus.finish()
        val = float(loss)
        end = now()
        schedule[bus.key] = bus.actual
        tape.stats = dict(
            mib=bus.sizes / 2**20,
            extra=bus.extra / 2**20,
            hits=bus.hits,
            misses=bus.misses,
            fw=mid - start,
            bw=end - mid,
            orders=len(bus.orders),
            used=len(bus.actual),
        )
        del tape.bus
        return val, tape
