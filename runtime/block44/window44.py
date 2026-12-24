"""BF16 storage and FP32 single-query local attention on the 65-token window."""

from functools import lru_cache
import sys, time
import torch
from fusion35 import launch
from train44 import kernels


@lru_cache(1)
def op():
    fn = kernels().aclrtlaunch_window44
    fn.argtypes = kernels().aclrtlaunch_route44.argtypes
    fn.restype = kernels().aclrtlaunch_route44.restype
    return fn


def window(q, k, v):
    assert q.shape == (1, 1, 4, 64) and k.shape == v.shape == (1, 65, 4, 64)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    out = torch.empty_like(q)
    launch(
        op(),
        torch.cat((q, k), 1).view(torch.float32),
        v.contiguous().view(torch.float32),
        out.view(torch.float32),
        4,
        65,
    )
    return out


if __name__ == "__main__":
    from stack import setup
    from replay import log

    setup(int(sys.argv[1]))
    torch.manual_seed(4403)
    for scale in [0.0, 1.0, 4.0, 16.0]:
        q = torch.randn(1, 1, 4, 64).mul_(scale).bfloat16().npu()
        k, v = torch.randn(2, 1, 65, 4, 64).bfloat16().npu().unbind()

        def original():
            scores = (q.float() * k.float()).sum(-1) * 0.125
            return (
                (scores.softmax(1)[..., None] * v.float())
                .sum(1, keepdim=True)
                .bfloat16()
            )

        a, b = original(), window(q, k, v)
        diff = (a - b).abs().float()
        log(scale=scale, diff=float(diff.max()), mae=float(diff.mean()))
        assert diff.max() < 0.02
    for func in (original, lambda: window(q, k, v)):
        for _ in range(20):
            func()
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(500):
            func()
        torch.npu.synchronize()
        log(ms=2 * (time.perf_counter() - start))
    log(done="window")
