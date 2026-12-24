"""Paired natural-text learning curves at six and twelve layers."""

import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from stack import Stack, setup, optimizer
from model35 import Dense
from model42 import Model, enable
from model48 import Stack48
from task import corpus
from data35 import sample
from replay import log

root = Path("block50/exp1")
steps = 4096
seed = 3501


class Full(Dense):
    def __init__(self, depth, seed):
        Stack.__init__(self, "F" * depth, seed, m=576)


def build(tag):
    if tag == "double":
        return Stack48(tag, seed).npu().activate()
    if tag == "u4":
        return enable(Model(tag, seed).npu())
    assert tag in ("full6", "full12")
    return Full(int(tag[4:]), seed).npu()


def save(net, label):
    path = root / (label + ".pt")
    tmp = path.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)
    log(saved=path.name, sha=hashlib.sha256(path.read_bytes()).hexdigest())


@torch.no_grad()
def assess(net, books, step, split="dev", n=12):
    net.eval()
    net._projection_key = None
    previous = net.explore
    net.explore = 0
    digest = hashlib.sha256()
    rows = []
    for i in range(n):
        x, q, y, _ = sample(
            books, np.random.default_rng(835102 + i), 8192, 1, "lm", row=[i]
        )
        for a in (x, q, y):
            digest.update(a.tobytes())
        z = net(torch.from_numpy(x), torch.from_numpy(q))[0][0].float()
        target = torch.from_numpy(y[0]).npu()
        rows.append(
            torch.stack(
                (F.cross_entropy(z, target), (z.argmax(-1) == target).float().mean())
            )
        )
    data = torch.stack(rows).cpu().double().numpy()
    assert np.isfinite(data).all()
    log(
        panel=split,
        step=step,
        n=n,
        digest=digest.hexdigest(),
        ppl=math.exp(data[:, 0].mean()),
        acc=float(data[:, 1].mean()),
        nll=data[:, 0].tolist(),
    )
    net.train()
    net.explore = previous


def main(card, tag):
    setup(int(card))
    net = build(tag)
    net.explore = 0
    tr, dev = corpus("../train"), corpus("../crossbooks")
    rng = np.random.default_rng(503501)
    order = np.concatenate(
        [rng.permutation(len(tr)) for _ in range(1 + steps // len(tr))]
    )
    log(
        arm=tag,
        params=sum(p.numel() for p in net.parameters()),
        seed=seed,
        steps=steps,
        train_rows=len(tr),
        supervised=8191,
        ff_full=576,
    )
    opt = optimizer(net)
    digest = hashlib.sha256()
    start = time.monotonic()
    q = torch.arange(8191)
    acc = []
    for i in range(1, steps + 1):
        lr = (
            0.0005
            * min(1, i / 100)
            * max(0.15, min(1, (steps - i + 1) / (0.30 * steps)))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        x = tr[order[i - 1 : i]].astype(np.int64)
        digest.update(x.tobytes())
        raw = torch.from_numpy(x)
        opt.zero_grad(set_to_none=False)
        net.explore = 2 if i <= 500 else 1 if i <= 1250 else 0
        z = net(raw, q)[0][0]
        assert z.shape == (8191, 32000)
        loss = F.cross_entropy(z, raw[0, 1:].npu())
        loss.backward()
        del z
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        acc.append(torch.stack((loss.detach(), grad.detach())))
        if i in (1, 2, 10, 25, 1670, steps) or i % 50 == 0:
            stats = torch.stack(acc).cpu().numpy()
            assert np.isfinite(stats).all() and (stats[:, 1] > 0).all()
            log(
                step=i,
                loss=float(stats[:, 0].mean()),
                grad=float(stats[:, 1].mean()),
                count=len(acc),
                lr=lr,
                sec=round(time.monotonic() - start, 2),
                digest=digest.hexdigest(),
                peak_mb=torch.npu.max_memory_allocated() // 2**20,
            )
            acc.clear()
        if i in (10, 100, 250, 1670, steps) or i % 500 == 0:
            assess(net, dev, i)
        if i in (1670, steps):
            save(net, f"{tag}-lm-{i}")
            assess(net, corpus("../nightbooks"), i, "test", 64)
    log(done=tag, step=i, digest=digest.hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:])
