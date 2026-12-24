"""Paired copy acquisition and expansion; train and assess each length before moving on."""

import sys, json, time, hashlib, os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from stack import setup, optimizer
from model35 import build
from fast35 import enable
from task import corpus
from data35 import sample
from replay import log

root = Path("block36")
lengths = (128, 256, 512, 1024, 2048, 4096, 8192)
budget = 14100  # 8192 tokens per step, 115507200 total


def draw(books, rng, t, held=False, wide=False):
    # Variable, unmarked natural substrings. Locations and widths are never model inputs.
    b = 8192 // t
    n = t // (256 if wide else 128) if t >= 256 else 1
    k = int(rng.choice([8, 12, 16, 24, 32] if wide else [6, 8, 10]))
    x = books[
        rng.integers(len(books), size=(b, 1)),
        rng.integers(8193 - t, size=(b, 1)) + np.arange(t),
    ].astype(np.int64)
    w = rng.choice([10, 14] if held else [8, 9, 11, 12, 13, 15, 16], (b, n))
    # At least 66 positions separate the source from its repeated cue.
    slot = 16 + k + 5
    bound = t - slot * n
    end = bound + slot * np.arange(n) + 15 + rng.integers(0, 6, n)
    src = rng.integers(15, np.minimum(bound - k, end - 65), size=(b, n))
    rows = np.arange(b)[:, None, None]
    lag = np.arange(-15, k + 1)
    part = x[rows, src[:, :, None] + lag]
    at = end[:, None] + lag
    x[rows, at] = np.where(lag[None, None, :] > -w[:, :, None], part, x[rows, at])
    q = (end[:, None] + np.arange(k)).reshape(-1)
    y = x[:, q + 1].copy()
    assert np.array_equal(y, part[:, :, 16:].reshape(b, -1))
    assert (end - src >= 66).all()
    return x, q, y, k


@torch.no_grad()
def assess(net, dev, t, panel, wide=False):
    net.eval()
    net._projection_key = None
    rng = np.random.default_rng(360000 + t + panel * 10000 + (100000 if wide else 0))
    pieces = []
    for _ in range(4 if not wide else 8):
        x, q, y, k = draw(dev, rng, t, True, wide)
        z = net(torch.from_numpy(x), torch.from_numpy(q))[0]
        correct = (z.argmax(-1).cpu().numpy() == y).reshape(-1, k)
        pieces.append(np.stack([correct[:, 0], correct.mean(-1), correct.all(-1)], 1))
    net.train()
    r = np.concatenate(pieces)
    return dict(
        n=len(r),
        first=float(r[:, 0].mean()),
        token=float(r[:, 1].mean()),
        exact=float(r[:, 2].mean()),
    )


def output(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def barrier(folder, kind, i, digest, ready):
    # Each optimizer sees the same data; neither arm promotes the other alone.
    peer = "dense" if kind == "sparse" else "sparse"
    folder.mkdir(parents=True, exist_ok=True)
    output(folder / f"{kind}-{i}.json", dict(digest=digest, ready=ready))
    path = folder / f"{peer}-{i}.json"
    start = time.monotonic()
    while not path.exists():
        if time.monotonic() - start > 600:
            raise TimeoutError(path)
        time.sleep(0.4)
    row = json.loads(path.read_text())
    assert row["digest"] == digest
    return ready and row["ready"]


def run(card, kind, tag):
    setup(int(card))
    smoke = tag.startswith("test")
    net = build(kind, 3501).npu()
    if kind == "sparse":
        enable(net, "route")
    tr, dev = corpus("../train"), corpus("../crossbooks")
    opt = optimizer(net)
    rng = np.random.default_rng(363501)
    digest = hashlib.sha256()
    step = 0
    start = time.monotonic()

    def save(label):
        dst = root / f"{tag}-{kind}-{label}.pt"
        tmp = dst.with_suffix(".tmp")
        torch.save(net.state_dict(), tmp)
        tmp.replace(dst)
        log(saved=dst.name, step=step, sha=hashlib.sha256(dst.read_bytes()).hexdigest())

    def update(t, task, data, lr):
        nonlocal step
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr
        x, q, y = data[:3]
        for a in (x, q, y):
            digest.update(a.tobytes())
        opt.zero_grad(set_to_none=False)
        net.explore = 2 if step <= 500 else 1 if step <= 1250 else 0
        z = net(torch.from_numpy(x), torch.from_numpy(q))[0]
        target = torch.from_numpy(y).npu()
        loss = F.cross_entropy(z.flatten(0, 1), target.flatten())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step <= 2 or step % 100 == 0 or smoke:
            assert torch.isfinite(loss) and torch.isfinite(grad)
            log(
                step=step,
                t=t,
                task=task,
                loss=float(loss),
                grad=float(grad),
                sec=round(time.monotonic() - start, 2),
                digest=digest.hexdigest(),
            )

    for t, minimum in zip(lengths, (1500, 500, 500, 500, 500, 500, 500)):
        streak = 0
        for j in range(1, 5001):
            lr = 0.001 * min(1, (step + 1) / 100) * (0.6 if t >= 4096 else 1)
            update(t, "copy", draw(tr, rng, t), lr)
            if smoke:
                log(smoke=t, scores=assess(net, dev, t, 0))
                break
            if j % 250 == 0:
                scores = assess(net, dev, t, (j // 250) % 2)
                passed = scores["first"] >= 0.85 and scores["token"] >= 0.90
                streak = streak + 1 if passed else 0
                ready = streak >= 2 and j >= minimum
                log(
                    check=step,
                    t=t,
                    local=j,
                    streak=streak,
                    ready=ready,
                    digest=digest.hexdigest(),
                    **scores,
                )
                both = barrier(root / tag, kind, step, digest.hexdigest(), ready)
                if both or j == 5000 or step >= budget - 100:
                    save(str(t))
                    log(
                        stage=t,
                        step=step,
                        passed=both,
                        seconds=round(time.monotonic() - start, 2),
                    )
                    if not both:
                        log(held=t, step=step)
                        return
                    break
    if smoke:
        log(done=tag)
        return
    # Second phase retains variable copy throughout, no source/offset supervision.
    opt = optimizer(net)
    remaining = budget - step
    log(mix_start=step, remaining=remaining)
    idx, streak, local = 2, 0, 0
    for j in range(remaining):
        task = (
            "copy",
            "lm",
            "copy",
            "update",
            "many",
            "copy",
            "lm",
            "many",
            "copy",
            "update",
        )[j % 10]
        t = lengths[idx]
        data = (
            draw(tr, rng, t, wide=True)
            if task == "copy"
            else sample(tr, rng, t, 8192 // t, task)
        )
        lr = (
            0.0005
            * min(1, (j + 1) / 100)
            * max(0.15, min(1, (remaining - j) / (0.3 * remaining)))
        )
        update(t, task, data, lr)
        local += 1
        if (j + 1) % 250 == 0 or j + 1 == remaining:
            scores = assess(net, dev, t, ((j + 1) // 250) % 2, True)
            passed = scores["first"] >= 0.85 and scores["token"] >= 0.90
            streak = streak + 1 if passed else 0
            log(
                mix_check=step,
                t=t,
                local=local,
                streak=streak,
                digest=digest.hexdigest(),
                **scores,
            )
            if (j + 1) % 1000 == 0 or j + 1 == remaining:
                save("final")
            if (
                idx < len(lengths) - 1
                and j + 1 < remaining
                and barrier(root / tag, kind, step, digest.hexdigest(), streak >= 2)
            ):
                save("mixed" + str(t))
                log(mix_promote=step, previous=t, next_t=t * 2)
                idx += 1
                streak = local = 0
    log(mix_last=t)
    log(done=tag, step=step, digest=digest.hexdigest())


if __name__ == "__main__":
    run(*sys.argv[1:])
