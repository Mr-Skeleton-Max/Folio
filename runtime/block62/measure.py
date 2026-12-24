"""Held-out PG19 text plus the same variable-width interventions as Block52."""

from pathlib import Path
import hashlib, json, sys, time
import torch
import numpy as np
from torch.nn import functional as F
from lm60 import (
    setup,
    ResidualStack,
    accelerate,
    packed,
    evaluate,
    data,
    log,
    sha,
    optimizer,
    tiled_loss,
)
from data35 import sample
import course
import importlib.util

spec = importlib.util.spec_from_file_location("cue38", "block38/train.py")
cue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cue)
draw = cue.draw
root = Path("block62")
meta = json.loads((data / "manifest.json").read_text())
sources = {
    "lm": (
        "block60/exp1/u4/lm-40960.pt",
        "a72a8cfc3d517c9e5759b0ae6dccb1837159d417b0f009a4feaa95cb31850bdc",
    ),
    "old": (
        "block52/exp1/identity-mixed-final.pt",
        "d390744c99e4d3ffcd71bad5bf16837619f5b511caffc1ff0afca2628f897f90",
    ),
}


def model(which):
    p, d = sources[which]
    assert sha(Path(p).read_bytes()) == d
    net = ResidualStack("identity", 3501)
    net.load_state_dict(
        torch.load(p, map_location="cpu", weights_only=True), strict=True
    )
    net = accelerate(net.npu().activate())
    net.explore = 0
    net._projection_key = None
    log(loaded=which, sha=d)
    return net


@torch.no_grad()
def panel(net, books, split, step):
    net.eval()
    net.explore = 0
    net._projection_key = None
    test = split == "test"
    seed = 835102 if test else 935102
    digest = hashlib.sha256()
    stats = []
    for i in range(len(books)):

        def predict(task, c, flip=0):
            s = seed + i * 1000 + 10 + c if task == "copy" else seed + i * 100 + 10 + c
            x, q, y, _ = sample(
                books,
                np.random.default_rng(s),
                8192,
                1,
                task,
                "held",
                flip,
                count=c,
                row=[i],
                noise=i % 4,
            )
            for a in (x, q, y):
                digest.update(a.tobytes())
            pred = net(torch.from_numpy(x), torch.from_numpy(q))[0].argmax(-1)
            return pred == torch.from_numpy(y).npu()

        vals = []
        for k in (8, 32, 64):
            a = predict("copy", k).reshape(-1, k)
            vals.extend(
                [a[:, 0].float().mean(), a.float().mean(), a.all(1).float().mean()]
            )
        for task, c, views in [("many", 5, 4), ("update", 2, 2)]:
            vals.append(
                torch.stack([predict(task, c, j) for j in range(views)])
                .all(0)
                .float()
                .mean()
            )
        stats.append(torch.stack(vals))
    scores = torch.stack(stats).cpu().numpy()
    keys = [
        f"{name}{k}" for k in (8, 32, 64) for name in ["first", "token", "exact"]
    ] + ["many5", "update"]
    log(
        retrieval=split,
        step=step,
        books=len(books),
        digest=digest.hexdigest(),
        scores=dict(zip(keys, scores.mean(0).tolist())),
        rows=scores.tolist(),
    )
    net.train()


def assess(net, step, test=False):
    split = "test" if test else "dev"
    books = packed(split + ".bin", meta)
    evaluate(net, books if test else books[:8], step, split, True)
    panel(net, books if test else books[:4], split, step)


def task_loss(net, t, batch):
    x, q, y = map(torch.from_numpy, batch[:3])
    if t < 256:
        return F.cross_entropy(net(x, q)[0].flatten(0, 1), y.flatten().npu())
    return tiled_loss(net, x, q, y)


def pilot(card, which):
    setup(int(card))
    net = model(which)
    assess(net, 0)
    if which == "lm":
        for t in [128, 256, 512, 1024, 2048, 4096, 8192]:
            rng = np.random.default_rng(62000 + t)
            tr = packed("train00.bin", meta)
            names = ["copy"] + (["many", "update"] if t in (512, 8192) else [])
            for task in names:
                net.zero_grad(set_to_none=True)
                net.explore = 2 if t == 128 else 0
                batch = (
                    draw(tr, rng, t)
                    if task == "copy"
                    else sample(tr, rng, t, 8192 // t, task)
                )
                loss = task_loss(net, t, batch)
                loss.backward()
                g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                assert torch.isfinite(loss) and torch.isfinite(g) and g > 0
                log(probe=t, task=task, loss=float(loss), grad=float(g))
        net.zero_grad(set_to_none=True)
    assess(net, 0, True)
    log(done=which)


if __name__ == "__main__":
    pilot(*sys.argv[1:])
