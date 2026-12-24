import torch, ctypes as C
from functools import lru_cache
from pathlib import Path
from match53 import lib, launch


@lru_cache(None)
def op():
    f = C.CDLL(
        str(Path(__file__).parent / "ascend/libledger57.so")
    ).aclrtlaunch_match57_grad
    f.argtypes = lib().aclrtlaunch_match53_grad.argtypes
    f.restype = C.c_int
    return f


def backward(ctx, g):
    codes, ids = ctx.saved_tensors
    table = codes.float() / 256
    b, n, d = ids.shape
    recipe = torch.cat((ids.unsqueeze(-2), g), -2)
    out = torch.zeros_like(table)
    launch(op(), table, recipe, out, b * n, len(table) - b * n)
    return out, None


if __name__ == "__main__":
    import sys
    from stack import setup
    from replay import log

    setup(int(sys.argv[1]))
    torch.manual_seed(57)
    for n, r, p in [
        (127, 81, 0.0),
        (256, 37, 0.33),
        (2048, 5000, 1.0),
        (32768, 200000, 0.95),
    ]:
        table = torch.randint(-127, 128, (r + n, 240)).npu().float() / 256
        ids = torch.randint(0, r, (n, 64)).masked_fill(torch.rand(n, 64) > p, -1)
        meta = torch.cat((ids.float()[:, None], torch.randn(n, 4, 64)), 1).npu()
        results = []
        for kernel in (lib().aclrtlaunch_match53_grad, op()):
            y = torch.empty_like(table)
            ms = []
            for i in range(9):
                y.zero_()
                a, b = (
                    torch.npu.Event(enable_timing=True),
                    torch.npu.Event(enable_timing=True),
                )
                a.record()
                launch(kernel, table, meta, y, n, r)
                b.record()
                b.synchronize()
                ms.append(a.elapsed_time(b))
            results.append(y)
            log(n=n, ms=sorted(ms[1:])[4])
        x, y = results
        log(
            n=n,
            query=float((x[r:] - y[r:]).abs().max()),
            key=float((x[:r] - y[:r]).abs().max()),
        )
        torch.testing.assert_close(x[r:], y[r:], atol=0, rtol=0)
        torch.testing.assert_close(x[:r], y[:r], atol=1e-4, rtol=1e-4)
    log(done=True)
