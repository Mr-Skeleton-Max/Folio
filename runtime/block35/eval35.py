"""Paired evaluation. Labels and source positions are never network inputs."""

import hashlib, json, sys, math, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from stack import setup
from task import corpus
from model35 import build
from data35 import sample

root = Path("block35")


def log(**v):
    print(json.dumps(v), flush=True)


def load(kind, run, seed=3501, final=True):
    model = build(kind, seed)
    path = root / f"{run}{kind}{seed}.pt"
    training = [
        json.loads(x)
        for x in (root / "out" / f"{run}-{kind}.log").read_text().splitlines()
        if x.startswith("{")
    ]
    if final:
        assert training[-1].get("done") == f"{kind}{seed}"
    receipt = [v for v in training if "saved" in v][-1]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt["sha"] == sha
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model = model.eval().npu()
    log(
        loaded=kind,
        sha=sha,
        step=receipt["step"],
        params=sum(v.numel() for v in model.parameters()),
    )
    return model


@torch.no_grad()
def run(card, kind, run, mode):
    setup(int(card))
    test = mode == "test"
    net = load(kind, run, final=mode != "progress")
    books = corpus("../nightbooks" if test else "../crossbooks")
    count = 64 if test else 4
    t = 8192 if test else 2048
    seed = 835102 if test else 935102
    rows = []
    h = hashlib.sha256()

    def infer(x, q, y, p):
        for a in (x, q, y):
            h.update(a.tobytes())
        tokens = torch.from_numpy(x)
        pos = torch.from_numpy(q)
        z, chosen, _ = net(tokens, pos)
        y = torch.from_numpy(y).npu()
        loss = (
            F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none")
            .cpu()
            .numpy()
        )
        pred = z.argmax(-1).cpu().numpy()
        ok = pred == y.cpu().numpy()
        route = {}
        if chosen is not None and p is not None:
            hit = {}
            for k, ids in (
                ("candidate", net.candidates),
                ("delivered", chosen.cpu().numpy()),
            ):
                hit[k] = (
                    ((ids[..., None] + 1) // 4 == p[:, :, None, :] // 4)
                    & (ids[..., None] >= 0)
                ).any(2)
            route = {k: v.all(-1).reshape(-1) for k, v in hit.items()}
            if p.shape[-1] == 2:
                goal = (
                    x[np.arange(x.shape[0])[:, None, None], p]
                    == y.cpu().numpy()[..., None]
                )
                route["gold_page"] = (hit["delivered"] & goal).any(-1).reshape(-1)
        return ok.flatten(), loss, route

    def report(i, task, split, size, ok, loss, rt, extra=None):
        v = dict(
            book=i,
            task=task,
            split=split,
            size=int(size),
            right=int(ok.sum()),
            n=int(ok.size),
            loss=float(loss.mean()),
            bits=np.packbits(ok).tobytes().hex(),
        )
        for k, a in rt.items():
            v[k] = int(a.sum())
            v[k + "_wrong"] = int((a & ~ok).sum())
        if extra:
            v.update(extra)
        rows.append(v)

    start = time.monotonic()
    for i in range(count):
        row = [i]
        x, q, y, p = sample(books, np.random.default_rng(seed + i), t, 1, "lm", row=row)
        report(i, "lm", "train", 0, *infer(x, q, y, p))
        for j, split in enumerate(("train", "held", "long")):
            for name, c in [("update", 2), ("many", 3), ("many", 4), ("many", 5)]:
                s = seed + i * 100 + j * 10 + c
                # Change one vote at a time, require the whole family to be correct.
                views = 2 if name == "update" else (3 if c == 4 else 2 + c // 2)
                outputs = []
                for flip in range(views):
                    x, q, y, p = sample(
                        books,
                        np.random.default_rng(s),
                        t,
                        1,
                        name,
                        split,
                        flip,
                        count=c,
                        row=row,
                        noise=i % 4,
                    )
                    outputs.append(infer(x, q, y, p))
                ok = np.logical_and.reduce([a[0] for a in outputs])
                rt = {
                    k: np.logical_and.reduce([a[2][k] for a in outputs])
                    for k in outputs[0][2]
                }
                report(
                    i,
                    name,
                    split,
                    c,
                    ok,
                    np.mean([a[1] for a in outputs], 0),
                    rt,
                    dict(views=views, noise=i % 4),
                )
            for k in (8, 32, 64):
                x, q, y, p = sample(
                    books,
                    np.random.default_rng(seed + i * 1000 + j * 10 + k),
                    t,
                    1,
                    "copy",
                    split,
                    count=k,
                    row=row,
                )
                ok, loss, rt = infer(x, q, y, p)
                prefix = ok.reshape(-1, k).cumprod(1).sum(1)
                report(
                    i,
                    "copy",
                    split,
                    k,
                    ok,
                    loss,
                    rt,
                    dict(
                        exact=int((prefix == k).sum()),
                        segments=len(prefix),
                        prefix=float(prefix.mean()),
                        exact_bits=np.packbits(prefix == k).tobytes().hex(),
                    ),
                )
        if i % 8 == 0:
            log(book=i, sec=time.monotonic() - start)
    for i in range(count):
        for name, c in [("update", 2), ("many", 4)]:
            variants = []
            for f in range(2):
                a, q, y, p = sample(
                    books,
                    np.random.default_rng(7400200 + i + seed),
                    t,
                    1,
                    name,
                    split="held",
                    flip=f,
                    count=c,
                    row=[64 + i],
                    single=True,
                )
                if f == 0:
                    orig = a.copy()
                else:
                    diff = np.flatnonzero(orig[0] != a[0])
                    assert (
                        len(diff) > 0
                        and diff[-1] < q[0] - 64
                        and (len(diff) == 1 if c == 4 else diff[-1] - diff[0] < 12)
                    )
                variants.append(infer(a, q, y, p))
            report(
                i,
                "isolated_" + name,
                "held",
                c,
                variants[0][0] & variants[1][0],
                np.mean([u[1] for u in variants], 0),
                {k: variants[0][2][k] & variants[1][2][k] for k in variants[0][2]},
            )
    assert all(math.isfinite(r["loss"]) for r in rows)
    out = root / "out" / f"{mode}-{run}-{kind}.jsonl"
    out.write_text("".join(json.dumps(v) + "\n" for v in rows))
    log(done=kind, digest=h.hexdigest(), n=len(rows), sec=time.monotonic() - start)


if __name__ == "__main__":
    run(*sys.argv[1:])
