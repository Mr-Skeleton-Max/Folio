import hashlib, sys, torch, gc, time, resource
from common53 import model
from task import corpus
from stack import setup, optimizer
from replay import log
from engine55 import backward_stream
import numpy as np


def test(tr, n, c, steps, mode, offset):
    gc.collect()
    torch.npu.empty_cache()
    net = model()
    opt = optimizer(net)
    flags, *nums = mode.split("_")
    policy = (flags, *map(int, nums))
    for i in range(steps):
        start = offset + i * (1048576 // 8192)
        raw = torch.from_numpy(
            tr[start : start + n // 8192].reshape(-1).astype(np.int64)
        )
        assert len(raw) == n
        for group in opt.param_groups:
            group["lr"] = 5e-6 * (i + 1)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        t = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        loss, tape = backward_stream(net, raw, c, policy)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        torch.npu.synchronize()
        sec = time.perf_counter() - t
        assert np.isfinite(loss) and np.isfinite(float(norm))
        log(
            arm=mode,
            step=i,
            n=n,
            chunk=c,
            secs=sec,
            peak=torch.npu.max_memory_allocated() / 2**30,
            reserve=torch.npu.max_memory_reserved() / 2**30,
            loss=loss,
            norm=float(norm),
            digest=hashlib.sha256(raw.numpy().tobytes()).hexdigest(),
            details=tape.stats,
            history_gib=getattr(tape, "host_bytes", 0) / 2**30,
            sent=tape.sent,
            received=tape.received,
            maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        )
        del tape


if __name__ == "__main__":
    setup(int(sys.argv[1]))
    tr = corpus("../train")
    for item in sys.argv[4:]:
        n, c, steps = map(int, item.split("/"))
        test(tr, n, c, steps, sys.argv[2], int(sys.argv[3]))
    log(done=True)
