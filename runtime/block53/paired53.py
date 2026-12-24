"""Same weights and data, paired full-language and mixed training. One optimizer per arm."""

import sys, gc, time
import numpy as np
import torch
from torch.nn import functional as F
from contextlib import nullcontext
from stack import setup, optimizer
from task import corpus
from data35 import sample
from common53 import model
from replay import log
from fast53 import optimize, criterion
from ram53 import Swap


def batch(tr, t, i, work):
    if work == "lm":
        x = torch.from_numpy(tr[101 + i : 102 + i, :t].astype(np.int64))
        return x, torch.arange(t - 1), x[0, 1:].npu()
    task = ("lm", "copy", "update", "many")[i % 4]
    x, q, y, _ = sample(tr, np.random.default_rng(35421 + i), t, 1, task)
    return torch.from_numpy(x), torch.from_numpy(q), torch.from_numpy(y.flatten()).npu()


def grad(net):
    return (
        torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
        .float()
        .cpu()
    )


def experiment(tr, work, arm, t, n, ref):
    gc.collect()
    torch.npu.empty_cache()
    net = model()
    if arm.startswith("old"):
        flags = []
    else:
        flags = ["match", "tile", "cold", "share", "ce"]
        if work != "lm":
            flags.append("mixed")
    if "base" in arm:
        flags.remove("share")
    if "origce" in arm:
        flags.remove("ce")
    optimize(net, flags)
    opt = optimizer(net)
    mode = arm.split("-")[-1]
    swap = Swap(4, 2, mode) if mode.startswith("budget") or mode == "all" else None
    ms = []
    mem = []
    losses = []
    for i in range(n):
        x, q, y = batch(tr, t, i, work)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        with swap.save() if swap else nullcontext():
            if "ce" in flags:
                loss = criterion(net, x, q, y, 512 if "small" in arm else 1024)
            else:
                loss = F.cross_entropy(net(x, q)[0][0], y)
        loss.backward()
        if i == 0:
            g = grad(net)
            if ref is None:
                ref = g
            log(
                check=arm,
                work=work,
                loss=float(loss),
                cos=float(F.cosine_similarity(ref.double(), g.double(), dim=0)),
                relative=float((ref - g).norm() / ref.norm()),
                size=g.numel(),
            )
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        torch.npu.synchronize()
        ms.append(1e3 * (time.perf_counter() - start))
        mem.append(torch.npu.max_memory_allocated() / 2**20)
        losses.append(float(loss))
    assert np.isfinite(losses).all()
    log(
        done=arm,
        work=work,
        t=t,
        steps=n,
        ms=float(np.median(ms[4:])),
        tps=t * 1000 / float(np.mean(ms[4:])),
        peak=max(mem[4:]),
        h2d=swap.downloaded / 2**20 if swap else 0,
        d2h=swap.total / 2**20 if swap else 0,
        mean_loss=float(np.mean(losses)),
        times=ms,
        losses=losses,
    )
    return ref


if __name__ == "__main__":
    card, work, t, n, *arms = sys.argv[1:]
    setup(int(card))
    tr = corpus("../train")
    ref = None
    for arm in arms:
        ref = experiment(tr, work, arm, int(t), int(n), ref)
