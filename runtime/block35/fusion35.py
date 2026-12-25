"""Fused causal 24-tap address alignment. Training tensors stay on the current NPU stream."""

import os
import ctypes as C
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
from stack import linear, norm


@lru_cache(None)
def library():
    C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
    C.CDLL("libruntime.so", mode=C.RTLD_GLOBAL)
    lib = C.CDLL(str(Path(__file__).with_name("ascend") / "libalign35.so"))
    for op in (
        lib.aclrtlaunch_align35_forward,
        lib.aclrtlaunch_align35_dw,
        lib.aclrtlaunch_scan35_stage,
        lib.aclrtlaunch_route35_top16,
    ):
        op.argtypes = [
            C.c_uint32,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_uint32,
            C.c_uint32,
        ]
        op.restype = C.c_uint32
    return lib


@lru_cache(None)
def queue():
    lib = C.CDLL(str(Path(__file__).with_name("ascend") / "libqueue35.so"))
    op = lib.enqueue35
    op.argtypes = [
        C.c_void_p,
        C.c_uint32,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_uint32,
        C.c_uint32,
    ]
    op.restype = C.c_int
    return op


def launch(op, a, b, y, tiles, per):
    assert a.is_contiguous() and b.is_contiguous() and y.is_contiguous()
    assert (
        a.dtype == b.dtype == y.dtype == torch.float32
        and a.device == b.device == y.device
        and a.device.type == "npu"
    )
    blocks = min(40, tiles)
    if os.environ.get("TASK_QUEUE_ENABLE") == "0":
        stream = torch.npu.current_stream().npu_stream
        status = op(
            blocks, stream, a.data_ptr(), b.data_ptr(), y.data_ptr(), tiles, per
        )
    else:
        status = queue()(
            op, blocks, a.data_ptr(), b.data_ptr(), y.data_ptr(), tiles, per
        )
    if status:
        raise RuntimeError(f"Ascend C launch status {status}")


class Filter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        b, t, c = x.shape
        assert t >= 64 and t % 64 == 0 and c == 192 and w.shape == (24, 192)
        padded = F.pad(x, (0, 0, 23, 0)).contiguous()
        out = x.new_empty((b, t, c))
        launch(
            library().aclrtlaunch_align35_forward,
            padded,
            w.contiguous(),
            out,
            b * t // 64,
            t // 64,
        )
        ctx.save_for_backward(padded, w)
        return out

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        b, t, c = g.shape
        g = g.contiguous()
        dx = torch.empty_like(g)
        launch(
            library().aclrtlaunch_align35_forward,
            F.pad(g, (0, 0, 0, 23)),
            w.flip(0).contiguous(),
            dx,
            b * t // 64,
            t // 64,
        )
        parts = g.new_empty((b * t // 64, 24, c))
        launch(library().aclrtlaunch_align35_dw, x, g, parts, b * t // 64, t // 64)
        return dx, parts.sum(0)


def fused_align(self, h, hist, mem, trail=None, *, normalize=F.normalize):
    assert trail is None
    x = norm(h, self.unit)
    query = mem + 0.12 * normalize(linear(x, self.second).float(), dim=-1)
    stats = torch.stack(
        [(hist * mem).sum(-1), mem.square().sum(-1), hist.square().sum(-1)], -1
    )
    gates = linear(x, self.gate).float() + self.affinity(stats)
    # exp(a+b)=exp(a)exp(b). The shared softmax denominator cancels in L2 normalization.
    values = torch.stack((hist, query), 2) * gates.exp()[..., None]
    taps = self.sign[:, None, :] * self.lag.exp()[..., None]
    pooled = Filter.apply(values.flatten(2), taps.flatten(1))
    key, ask = normalize(pooled.view(*h.shape[:2], 2, 96), dim=-1, eps=1e-5).unbind(2)
    return key, ask, None


@lru_cache(None)
def scan_queue():
    lib = C.CDLL(str(Path(__file__).with_name("ascend") / "libqueue35.so"))
    op = lib.enqueue_scan35
    op.argtypes = [
        C.c_void_p,
        C.c_uint32,
        C.c_void_p,
        C.c_void_p,
        C.c_uint32,
        C.c_uint32,
        C.c_uint32,
    ]
    op.restype = C.c_int
    return op


def compose(a, b, steps):
    n, h, _ = b.shape
    rows = n * h
    assert rows % 64 == 0 and b.size(2) == 96
    packed = torch.cat([a.expand(n, h, 8).reshape(-1), b.reshape(-1)])
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        other = torch.empty_like(packed)
        status = scan_queue()(
            library().aclrtlaunch_scan35_stage,
            40,
            packed.data_ptr(),
            other.data_ptr(),
            rows,
            h,
            steps,
        )
        if status:
            raise RuntimeError(f"Scan submission failed: {status}")
        packed = other if steps % 2 else packed
        return packed[rows * 8 :].view(n, h, 96)
    for stage in range(steps):
        result = torch.empty_like(packed)
        launch(
            library().aclrtlaunch_scan35_stage, packed, packed, result, rows, h << stage
        )
        packed = result
    return packed[rows * 8 :].view(n, h, 96)


class Inclusive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, steps):
        y = compose(a, b, steps)
        ctx.save_for_backward(a, y)
        ctx.steps = steps
        return y

    @staticmethod
    def backward(ctx, dy):
        a, y = ctx.saved_tensors
        # Adjoint of y_i=b_i+a_i*y_(i-1) is the same scan in reverse.
        back = F.pad(a[1:], (0, 0, 0, 0, 0, 1)).flip(0)
        grad = compose(back, dy.flip(0), ctx.steps).flip(0)
        da = (F.pad(y[:-1], (0, 0, 0, 0, 1, 0)) * grad).sum(-1, keepdim=True)
        return da, grad, None


def fused_scan(self, raw, history):
    ordered, order, undo = self.grouped
    v = history.flatten(0, 1).index_select(0, order)
    ok = F.pad(ordered[1:] == ordered[:-1], (1, 0))[:, None, None]
    steps = (raw.size(1) - 1).bit_length()

    def prior(w):
        result = Inclusive.apply((1 - w) * ok, w * v[:, None], steps)
        return F.pad(result[:-1], (0, 0, 0, 0, 1, 0)) * ok

    m = prior(self.rate())
    trace = prior(self.write(v, m))
    return F.normalize(
        trace[:, 0].index_select(0, undo).view_as(history), dim=-1, eps=1e-5
    )


def bucket_top16(writes, requests, q):
    b, t, h = writes.shape
    n, slots = requests.shape[1:]
    assert h == 4 and 0 < t <= 8192 and t % 256 == 0
    assert slots in (4, 7, 10) and 0 < n <= t and q.numel() == n
    tags = writes.transpose(1, 2).contiguous()
    req = torch.cat(
        [F.pad(requests, (0, 15 - slots)), q.float()[None, :, None].expand(b, -1, 1)],
        -1,
    )
    out = writes.new_empty((b, n, slots * 16))
    launch(
        library().aclrtlaunch_route35_top16,
        tags,
        req,
        out,
        b * n * slots,
        t | (n << 14) | (slots << 28),
    )
    return out
