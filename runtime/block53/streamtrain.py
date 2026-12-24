"""Numerical and scaling checks for the bounded-device training path."""

import sys, time, gc
import numpy as np
import torch
from torch.nn import functional as F
from ooc53 import train_stream
from async53 import PinnedTape, Pipeline
from tape53 import Tape
from common53 import model
from stack import setup, optimizer
from task import corpus
from replay import log
from fast53 import optimize
from paired53 import grad


def ready():
    return optimize(model(), ["match", "tile", "ce", "cold"])


def raw_input(tr, t, rep, i):
    a = tr[101 + i : 101 + i + (t + 8191) // 8192].reshape(-1)[:t].astype(np.int64)
    if rep:
        a[t // 2 :] = a[: t // 2]
    return torch.from_numpy(a)


def check(tr, t, c, tail):
    x = raw_input(tr, t, tail, 0)
    ref = ready()
    q = torch.arange(t - 1)
    h, chosen, _ = ref(x[None], q)
    weight = ref.upper.net.embed.weight
    w = torch.cat(
        [0.16 * F.normalize(weight[:, :64].float(), dim=-1), weight[:, 64:]], -1
    ).bfloat16()
    idx = t - c if tail else 0
    loss = F.cross_entropy(F.linear(h[0, idx:], w).float(), x[idx + 1 :].npu())
    loss.backward()
    baseline = grad(ref).double()
    old = float(loss)
    expected = [ref.lower_ids.cpu().numpy(), chosen.cpu().numpy()]
    log(ref=old, n=t, chunk=c, tail=tail)
    del ref, h, w, weight, loss
    net = ready()
    value, tape = train_stream(net, x, c, tail)
    g = grad(net).double()

    def routes(block):
        return np.concatenate([tape.routes[block, s] for s in range(0, t, c)], 1)

    agreement = [
        float((routes(i)[:, : a.shape[1]] == a).mean()) for i, a in enumerate(expected)
    ]
    log(
        check=t,
        chunk=c,
        tail=tail,
        loss=value,
        delta=value - old,
        cos=float(F.cosine_similarity(g, baseline, dim=0)),
        rel=float((g - baseline).norm() / baseline.norm()),
        match=agreement,
        cross=tape.cross,
    )
    assert torch.isfinite(g).all()


def scale(tr, t, chunk, steps, storage=Tape):
    gc.collect()
    torch.npu.empty_cache()
    net = ready()
    opt = optimizer(net)
    times = []
    peaks = []
    for i in range(steps):
        x = raw_input(tr, t, False, i)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=False)
        value, tape = train_stream(net, x, chunk, storage=storage)
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        torch.npu.synchronize()
        ms = (time.perf_counter() - start) * 1e3
        peak = torch.npu.max_memory_allocated() / 2**20
        times.append(ms)
        peaks.append(peak)
        log(
            step=i,
            redraw=None if getattr(tape, "replay", False) else tape.redraw,
            rerank=None if getattr(tape, "replay", False) else tape.rerank,
            n=t,
            c=chunk,
            ms=ms,
            peak=peak,
            loss=value,
            grad=float(g),
            cross=None if storage is Pipeline else tape.cross,
            host=tape.host_bytes / 2**20,
            d2h=tape.sent / 2**20,
            h2d=tape.received / 2**20,
        )
        del tape
    log(
        done=t,
        storage=storage.__name__,
        chunk=chunk,
        tps=1000 * t / np.mean(times[1:]),
        peak=max(peaks[1:]),
        steps=steps,
    )


if __name__ == "__main__":
    setup(int(sys.argv[1]))
    tr = corpus("../train")
    for cmd in sys.argv[2:]:
        op, t, c, k = cmd.split("/")
        if op == "a":
            scale(tr, int(t), int(c), int(k), Pipeline)
        elif op == "p":
            scale(tr, int(t), int(c), int(k), PinnedTape)
        else:
            (check if op == "c" else scale)(tr, int(t), int(c), int(k))
