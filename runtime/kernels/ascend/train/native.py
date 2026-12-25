"""Shared stream submission for the eight-pointer Ascend C training kernels."""

import ctypes as C
import os
from functools import lru_cache
from pathlib import Path

import torch
from fusion35 import library

ROOT = Path(__file__).parent


@lru_cache(None)
def kernel(name):
    library()
    # The reader's submission bridge takes an arbitrary launch function,
    # eight GM addresses and two unsigned scalars. No host data transfer.
    submit = C.CDLL(str(ROOT.parent / "reader/libqueue67.so")).enqueue67
    fn = getattr(C.CDLL(str(ROOT / "libfolio_train.so")), "aclrtlaunch_" + name)
    submit.argtypes = [C.c_void_p] * 9 + [C.c_uint32] * 2
    submit.restype = C.c_int
    fn.argtypes = [C.c_uint32, C.c_void_p] + submit.argtypes[1:]
    fn.restype = C.c_uint32
    return fn, submit


def launch(name, arrays, size, flags=0):
    fn, submit = kernel(name)
    device = arrays[0].device
    if (
        device.type != "npu"
        or len(arrays) > 8
        or any(t.device != device or not t.is_contiguous() for t in arrays)
    ):
        raise ValueError(f"{name} needs contiguous tensors on one NPU")
    ptrs = [t.data_ptr() for t in arrays]
    ptrs.extend([ptrs[0]] * (8 - len(ptrs)))
    if os.environ.get("TASK_QUEUE_ENABLE") == "0":
        status = fn(40, torch.npu.current_stream().npu_stream, *ptrs, size, flags)
    else:
        status = submit(fn, *ptrs, size, flags)
    if status:
        raise RuntimeError(f"{name} submission failed ({status})")


class _Normalize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        ctx.flags = (2 if eps == 1e-5 else 0) + (4 if x.shape[-1] == 64 else 0)
        a = x.contiguous()
        y = torch.empty_like(a)
        r = x.new_empty(x.numel() // x.shape[-1])
        launch("unit_norm", (a, y, a, a, r), r.numel(), ctx.flags)
        ctx.save_for_backward(y, r)
        return y

    @staticmethod
    def backward(ctx, g):
        y, r = ctx.saved_tensors
        h = torch.empty_like(y, memory_format=torch.contiguous_format)
        launch(
            "unit_norm",
            (y, y, g.contiguous(), h, r),
            r.numel(),
            ctx.flags | 1,
        )
        return h, None


def normalize(x, dim=-1, eps=1e-12):
    if (
        x.dtype != torch.float32
        or dim != -1
        or x.shape[-1] not in (64, 96)
        or x.numel() % (128 * x.shape[-1])
        or eps not in (1e-5, 1e-12)
    ):
        return torch.nn.functional.normalize(x, dim=dim, eps=eps)
    return _Normalize.apply(x, eps)


class _Window(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if x.shape not in ((1, 8199, 32), (1, 32775, 32)) or x.dtype != torch.bfloat16:
            raise ValueError("expected seven rows of left padding")
        out = x.new_empty((1, x.size(1) - 7, 8, 32))
        _taps(x, out, 0)
        return out

    @staticmethod
    def backward(ctx, g):
        dx = g.new_empty((1, g.size(1) + 7, 32))
        _taps(g.contiguous(), dx, 1)
        return dx


@lru_cache(None)
def _tap_kernel():
    proto = library().aclrtlaunch_scan35_stage
    fn = C.CDLL(str(ROOT / "libfolio_train.so")).aclrtlaunch_taps8
    fn.argtypes = proto.argtypes
    fn.restype = proto.restype
    return fn


def _taps(x, out, back):
    from fusion35 import launch as submit

    y = x.view(torch.float32)
    blocks = (x if back else out).size(1) // 64
    submit(_tap_kernel(), y, y, out.view(torch.float32), blocks, back)


def window(x, width):
    if width != 8:
        raise ValueError("expected eight local taps")
    return _Window.apply(x)
