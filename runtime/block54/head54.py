import time, sys
import torch
import torch.nn.functional as F
from fast53 import TokenLoss
from stack import setup
from replay import log


class Tiled(TokenLoss):
    @staticmethod
    def forward(ctx, x, w, target, tile):
        dx = torch.empty_like(x)
        dw = torch.zeros_like(w, dtype=torch.float32)
        loss = x.new_zeros((), dtype=torch.float32)
        n = len(target)
        tile = size
        unit = 1.0 / n
        for i in range(0, n, tile):
            sl = slice(i, i + tile)
            h = x[sl]
            logits = F.linear(h, w)
            idx = target[sl, None]
            if method == "soft":
                prob = logits.float().softmax(-1)
                correct = prob.gather(-1, idx)
                loss.sub_(correct.log().sum() * unit)
                prob.scatter_(-1, idx, correct - 1.0)
            else:
                z = logits.float().log_softmax(-1)
                answer = z.gather(-1, idx)
                loss.sub_(answer.sum() * unit)
                prob = z.exp_()
                prob.scatter_(-1, idx, answer.exp() - 1.0)
            dz = (prob.mul_(unit)).bfloat16()
            dx[sl].copy_(dz @ w)
            dw.add_(dz.T @ h)
            del logits, prob, dz
        ctx.save_for_backward(dx, dw.bfloat16())
        return loss


method = "log"
size = 1024
if __name__ == "__main__":
    setup(int(sys.argv[1]))
    n = 32768
    torch.manual_seed(834)
    x = torch.randn(n, 256, device="npu").bfloat16().requires_grad_(True)
    w = (torch.randn(32000, 256, device="npu") * 0.2).bfloat16().requires_grad_(True)
    target = torch.randint(32000, (n,), device="npu")
    for method, size in [
        ("original", 512),
        ("original", 2048),
        ("log", 512),
        ("log", 1024),
        ("log", 2048),
        ("soft", 1024),
    ]:
        head = TokenLoss if method == "original" else Tiled
        times = []
        for i in range(5):
            x.grad = None
            w.grad = None
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            start = time.perf_counter()
            l = head.apply(x, w, target, size)
            l.backward()
            torch.npu.synchronize()
            times.append(time.perf_counter() - start)
            if i == 0 and method == "original" and size == 512:
                xx = x.grad.float()
                ww = w.grad.float()
        log(
            mode=method,
            n=size,
            elapsed=sum(times[1:]) / 4,
            peak=torch.npu.max_memory_allocated() / 2**20,
            ce=float(l),
            dx=float((x.grad - xx).norm() / xx.norm()),
            dw=float((w.grad - ww).norm() / ww.norm()),
        )
