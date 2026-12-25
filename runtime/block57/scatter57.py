"""Fused BF16 interleave, positional chain rule and FP32 accumulation."""

import ctypes as C
import os
from functools import lru_cache
from pathlib import Path
import torch
from contextlib import contextmanager
import torch_npu
from advanced import gather
import late56


@lru_cache(None)
def kernels():
    C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
    C.CDLL("libruntime.so", mode=C.RTLD_GLOBAL)
    d = Path(__file__).parent / "ascend"
    f = C.CDLL(str(d / "libledger57.so")).aclrtlaunch_scatter57
    f.argtypes = [C.c_uint32] + [C.c_void_p] * 6 + [C.c_uint32] * 2
    f.restype = C.c_uint32
    enqueue = C.CDLL(str(d / "libqueue57.so")).enqueue57
    enqueue.argtypes = [C.c_void_p, C.c_uint32] + [C.c_void_p] * 5 + [C.c_uint32] * 2
    enqueue.restype = C.c_int
    return f, enqueue


def scatter(k, v, right, flat, n):
    total = flat.numel()
    assert 0 < total < 2**23 and total % 32 == 0
    assert (
        k.shape == v.shape and k.numel() == total * 256 and right.numel() == total * 4
    )
    assert all(
        x.dtype == torch.bfloat16 and x.device == flat.device for x in (k, v, right)
    )
    assert flat.device.type == "npu" and 0 < n < 2**22
    k, v, right, idx = (
        k.contiguous(),
        v.contiguous(),
        right.contiguous(),
        flat.int().contiguous(),
    )
    z = torch.zeros((n, 512), dtype=torch.float32, device=k.device)
    f, enqueue = kernels()
    args = [x.data_ptr() for x in (k, v, right, idx, z)] + [total, n]
    if os.environ.get("TASK_QUEUE_ENABLE") == "0":
        status = f(40, torch.npu.current_stream().npu_stream, *args)
    else:
        status = enqueue(f, 40, *args)
    if status:
        raise RuntimeError("scatter57 launch failed")
    return z.bfloat16()


def backward(ctx, dy, *, collect=gather):
    q, kv, flat, right, mask, y, mx, den = ctx.saved_tensors
    width = right.shape[1]
    k, v = collect(kv, flat, width, right)
    dq, dk, dv, _ = torch_npu.npu_fusion_attention_grad(
        q,
        k,
        v,
        dy.contiguous(),
        4,
        "BSH",
        atten_mask=mask,
        softmax_max=mx,
        softmax_sum=den,
        attention_in=y,
        scale_value=0.125,
        keep_prob=1.0,
        sparse_mode=1,
        inner_precise=1,
    )
    del k, v
    return dq, scatter(dk, dv, right, flat, len(kv)), None, None, None, None, None, None


@contextmanager
def fused(active):
    old = late56.Late.backward
    try:
        if active:
            late56.Late.backward = staticmethod(backward)
        yield
    finally:
        late56.Late.backward = staticmethod(old)


if __name__ == "__main__":
    from stack import setup
    from replay import log
    import sys

    setup(int(sys.argv[1]))
    torch.manual_seed(730)
    for groups, width, n in ((2, 64, 64), (8, 4096, 10000), (64, 24576, 55000)):
        flat = torch.cat([torch.randperm(n)[:width] for _ in range(groups)]).npu()
        k = torch.randn((groups, width, 256), device=flat.device).bfloat16()
        v = torch.randn_like(k)
        right = torch.rand((groups, width, 4, 1), device=flat.device).bfloat16()

        def reference(k, v, right, flat, n):
            a = k.view(-1, width, 4, 64)
            a[..., 32:].mul_(right)
            rows = torch.cat((a, v.view_as(a)), -1).view(-1, 512)
            return rows.new_zeros(n, 512).index_add_(0, flat, rows)

        vals = []
        for fn in reference, scatter:
            times = []
            for i in range(9):
                b = k.clone()
                start, end = (
                    torch.npu.Event(enable_timing=True),
                    torch.npu.Event(enable_timing=True),
                )
                start.record()
                y = fn(b, v, right, flat, n)
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            log(kernel=fn.__name__, groups=groups, width=width, ms=sorted(times[1:])[4])
            vals.append(y.float())
        a, b = vals
        err = float((a - b).norm() / a.norm())
        log(relative=err, maximum=float((a - b).abs().max()))
        assert err < 0.015
    log(done=True)
