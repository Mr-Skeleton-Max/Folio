"""Replay the small projection subgraph. Flash attention itself runs only once."""

import torch, torch_npu
from stack import linear, norm
from advanced import Rebuild, gather
from geometry53 import Rotate
import advanced
from contextlib import contextmanager

hooks = torch.autograd.graph.saved_tensors_hooks


class Replay:
    def __init__(self, bus, fn, *values):
        self.fn = fn
        self.bus = bus
        self.args = [(bus.stash(x), x.requires_grad) for x in values]
        self.n = 0
        self.items = None

    def mark(self, x):
        i = self.n
        self.n += 1
        return i

    def run(self, *args):
        with hooks(self.mark, self.restore):
            return self.fn(*args)

    def rebuild(self):
        self.items = []

        def capture(x):
            self.items.append(x.detach())
            return None

        inputs = [
            self.bus.unpack(r).detach().requires_grad_(req) for r, req in self.args
        ]
        with torch.enable_grad(), hooks(capture, lambda x: x):
            ys = self.fn(*inputs)
        if len(self.items) != self.n:
            raise RuntimeError("projection saved tensor count changed")
        self.outputs = [y.detach() for y in ys]
        self.args = None

    def restore(self, i):
        if self.items is None:
            self.rebuild()
        data = self.items if i >= 0 else self.outputs
        v = data[i]
        data[i] = None
        return v


def layer(self, x, layout):
    g = layout.geom
    tape = layout.tape
    bus = tape.bus
    b, t, c = x.shape
    cs, scale, left, flat, right, width = (
        g.cs,
        g.scale,
        g.left,
        g.flat,
        g.right,
        g.width,
    )

    def projections(inp, *past):
        if getattr(tape, "fused_replay", False):
            from kernels.ascend.train.projections import READER, project
            from kernels.ascend.train.stream_ops import Gather

            q, k, v = project(self, inp, READER, None, cs)
            collect = Gather.apply
        else:
            q, k, v = (
                linear(norm(inp, self.attn), self.qkv)
                .view(b, t, 3, self.h, self.d)
                .unbind(2)
            )
            q = Rotate.apply(norm(q, self.q), cs)
            k = Rotate.apply(norm(k, self.k), cs)
            collect = gather
        qc, qp = q.chunk(2, -1)
        if scale is not None:
            qc = qc * scale
        qq = torch.cat((qc, qp * left), -1).view(-1, 512, 256)
        now = torch.cat((k, v.contiguous()), -1).reshape(t, 512)
        kv = torch.cat((past[0], now), 0) if past else now
        kk, vv = collect(kv, flat, width, right)
        return now, qq, kk, vv

    old = (
        (tape.get(layout.i, g.prev if layout.i == 1 else None),) if len(g.prev) else ()
    )
    remat = Replay(bus, projections, x, *old)
    now, qq, kk, vv = remat.run(x, *old)
    tape.put(layout.i, now if layout.i == 1 else now[-64:], tail=layout.i != 1)
    index = {a.data_ptr(): i for i, a in enumerate((qq, kk, vv), -3)}

    def put(a):
        i = index.get(a.data_ptr())
        return i if i is not None else bus.pack(a)

    def get(r):
        return remat.restore(r) if isinstance(r, int) else bus.unpack(r)

    with hooks(put, get):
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
    h = x + linear(y.view(b, t, c), self.out)
    return finish(h, self)


def finish(h, layer):
    return h + Rebuild.apply(
        norm(h, layer.ffn), layer.gate.weight.bfloat16(), layer.down.weight.bfloat16()
    )


@contextmanager
def patch(style):
    old = advanced.feed
    try:
        if "q" in style:
            advanced.feed = layer
        yield
    finally:
        advanced.feed = old
