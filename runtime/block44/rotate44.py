"""Single-launch positional channel transform for U4, with the exact transpose."""

from functools import lru_cache
from types import MethodType
import torch
import torch_npu
from stack import Block
from fusion35 import launch
from train44 import kernels


@lru_cache(1)
def op():
    fn = kernels().aclrtlaunch_rotate44
    fn.argtypes = kernels().aclrtlaunch_route44.argtypes
    fn.restype = kernels().aclrtlaunch_route44.restype
    return fn


def pack(pos):
    theta = pos.float()[:, None] / (1e5 ** (torch.arange(0, 32, 2) / 32))[None]
    return (
        torch.stack((theta.cos(), theta.sin()))
        .bfloat16()[:, :, None, :]
        .expand(-1, -1, 4, -1)
        .contiguous()
    )


@lru_cache(12)
def coefficients(t, device):
    return pack(torch.arange(t)).to(device)


def rotate(x, cs, inverse=False):
    x = x.contiguous()
    y = torch.empty_like(x)
    t = x.shape[1]
    assert (
        x.dtype == cs.dtype == torch.bfloat16
        and x.shape[2:] == (4, 64)
        and cs.shape == (2, t, 4, 16)
    )
    width = 16 if t % 16 == 0 else 1
    # The generic launcher transports raw bytes in 32-bit containers.
    launch(
        op(),
        x.view(torch.float32),
        cs.view(torch.float32),
        y.view(torch.float32),
        x.shape[0] * t // width,
        width | (t << 8) | (int(inverse) << 31),
    )
    return y


class Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cs):
        ctx.save_for_backward(cs)
        return rotate(x, cs)

    @staticmethod
    def backward(ctx, grad):
        return rotate(grad, ctx.saved_tensors[0], True), None


class Layout:
    def __init__(self, original):
        self.a = original

    def apply(self, q, k, v):
        a = self.a
        cs = coefficients(a.t, q.device)
        qc, qp = Rotate.apply(q, cs).chunk(2, -1)
        if a.scale is not None:
            qc = qc * a.scale
        qq = torch.cat((qc, qp * a.left), -1).reshape(-1, a.u, 256)
        kc, kp = a.select(Rotate.apply(k, cs)).chunk(2, -1)
        kk = torch.cat((kc, kp * a.right), -1).reshape(-1, a.n, 256)
        vv = a.select(v).reshape(-1, a.n, 256)
        y = torch_npu.npu_fusion_attention(
            qq,
            kk,
            vv,
            4,
            "BSH",
            atten_mask=a.mask,
            scale=0.125,
            keep_prob=1.0,
            sparse_mode=1,
            inner_precise=1,
        )[0]
        return y.reshape_as(q)


def block(self, x, layout):
    return Block.forward(self, x, Layout(layout))


def attach(model):
    for layer in model.net.layers[1:5]:
        layer.forward = MethodType(block, layer)
    return model


class Position:
    def __init__(self, at, dev, tile):
        self.pos = at
        self.tile = tile
        self.cs = pack(at).to(dev, non_blocking=True)
        self.c = self.cs[0:1, :, :1]
        self.s = self.cs[1:2, :, :1]

    def rotate(self, x):
        return rotate(x, self.cs)


if __name__ == "__main__":
    import sys, time
    from stack import setup
    from replay import log

    setup(int(sys.argv[1]))
    for t in (1, 64, 512, 1024, 8192):
        cs = coefficients(t, torch.device("npu:" + sys.argv[1]))
        x = torch.randn(1, t, 4, 64).bfloat16().npu().requires_grad_()

        def old():
            a, u, v = x.split((32, 16, 16), -1)
            c, s = cs.unbind(0)
            return torch.cat((a, u * c - v * s, u * s + v * c), -1)

        def new():
            return Rotate.apply(x, cs)

        a, b = old(), new()
        dy = torch.randn_like(a)
        da, db = [torch.autograd.grad(r, x, dy)[0] for r in (a, b)]
        err = [float((v - w).abs().max()) for v, w in [(a, b), (da, db)]]
        log(t=t, errors=err)
        assert max(err) == 0
        with torch.no_grad():
            times = []
            for f in [old, new]:
                for _ in range(6):
                    f()
                torch.npu.synchronize()
                start = time.perf_counter()
                for _ in range(100):
                    f()
                torch.npu.synchronize()
                times.append(round((time.perf_counter() - start) * 10, 4))
            log(t=t, ms=times)
    log(done="rotate44")
