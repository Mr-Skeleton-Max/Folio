"""One scratch continuous-residual run, paced by the original twin-module gates."""

import hashlib
import os
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from stack import setup, optimizer
from residual51 import ResidualStack
from task import corpus
from data35 import sample
import course
from train import draw
from replay import log
import lm50

root = Path("block52/exp1")
seed = 3501
tag = "identity"
course.root = lm50.root = root
course.draw = draw


def records(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]


ref = records(Path("block48/pair2/double-sparse.log"))
assert ref[-1]["step"] == course.budget == 14100 and ref[-1]["done"] == "double"
ends = {r["stage"]: r["step"] for r in ref if "stage" in r}
promotes = {r["previous"]: r["mix_promote"] for r in ref if "mix_promote" in r}
checks = {
    r.get("step", r.get("check", r.get("mix_check"))): r["digest"]
    for r in ref
    if "digest" in r
}
assert tuple(ends) == course.lengths and max(ends.values()) == 5750


def initial(kind, seed):
    net = ResidualStack(tag, seed)
    digest = hashlib.sha256()
    for p in net.parameters():
        digest.update(p.detach().numpy().tobytes())
    n = sum(p.numel() for p in net.parameters())
    assert n == ref[0]["params"]
    if digest.hexdigest() != ref[0]["initial"]:
        if os.environ.get("FOLIO_ALLOW_NEW_INIT") != "1":
            raise RuntimeError("Initialization differs from the archived run. See docs/reproduce.md.")
        log(new_initialization=True, archived=ref[0]["initial"], actual=digest.hexdigest())
    log(variant=tag, seed=seed, params=n, initial=digest.hexdigest())
    return net


def copy_course(card):
    course.build = initial
    course.enable = ResidualStack.activate
    planned = iter(ends.items())
    t, end = next(planned)
    paired = True
    last = 0

    def gate(folder, kind, i, digest, ready):
        nonlocal t, end, paired, last
        if paired:
            assert digest == checks[i], i
        if i < end:
            return False
        if not ready:
            log(delayed=i, phase="copy", length=t, planned=end)
            paired = False
            return False
        last = i
        t, end = next(planned, (None, None))
        return True

    class CopyDone(Exception):
        pass

    def once(net):
        if last:
            assert t is None and last >= 5750
            raise CopyDone
        return optimizer(net)

    course.optimizer = once
    course.barrier = gate
    try:
        course.run(card, "sparse", tag)
    except CopyDone:
        log(copy_done=last, paired=paired)
    else:
        raise RuntimeError("Copy stage stopped without clearing the final gate")


def mixed(card):
    setup(int(card))
    notes = records(root / "copy.log")
    assert "copy_done" in notes[-1]
    stages = [r for r in notes if "stage" in r]
    assert (
        all(r["passed"] for r in stages)
        and tuple(r["stage"] for r in stages) == course.lengths
    )
    tr, dev, test = [
        corpus("../" + name) for name in ("train", "crossbooks", "nightbooks")
    ]
    rng = np.random.default_rng(363501)
    h = hashlib.sha256()
    step = 0
    paired = notes[-1]["paired"]
    for stage in stages:
        for _ in range(step, stage["step"]):
            for a in draw(tr, rng, stage["stage"])[:3]:
                h.update(a.tobytes())
        step = stage["step"]
        assert h.hexdigest() == next(
            r["digest"] for r in notes if r.get("check") == step
        )
    path = root / "identity-sparse-8192.pt"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == next(r["sha"] for r in notes if r.get("saved") == path.name)
    net = ResidualStack(tag, seed)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net = net.npu().activate()
    opt = optimizer(net)
    remaining = course.budget - step
    log(
        mix_start=step,
        remaining=remaining,
        source=sha,
        prefix=h.hexdigest(),
        paired=paired,
    )
    lm50.assess(net, test, step, "curve", 16)
    tasks = (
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
    )
    start = time.monotonic()
    t = 512
    streak = 0
    for j in range(remaining):
        task = tasks[j % 10]
        data = (
            draw(tr, rng, t, wide=True)
            if task == "copy"
            else sample(tr, rng, t, 8192 // t, task)
        )
        x, q, y = data[:3]
        step += 1
        for a in (x, q, y):
            h.update(a.tobytes())
        if paired and step in checks:
            assert h.hexdigest() == checks[step], step
        for g in opt.param_groups:
            g["lr"] = (
                0.0005
                * min(1, (j + 1) / 100)
                * max(0.15, min(1, (remaining - j) / (0.3 * remaining)))
            )
        opt.zero_grad(set_to_none=False)
        z = net(torch.from_numpy(x), torch.from_numpy(q))[0]
        loss = F.cross_entropy(z.flatten(0, 1), torch.from_numpy(y).npu().flatten())
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if j < 10 or step % 100 == 0:
            assert (
                torch.isfinite(loss)
                and torch.isfinite(grad)
                and grad > 0
                and net.upper.net.final.abs().max() > 0
            )
            if j < 10:
                log(restart_step=step, task=task, loss=float(loss), grad=float(grad))
            else:
                log(
                    step=step,
                    t=t,
                    task=task,
                    loss=float(loss),
                    grad=float(grad),
                    digest=h.hexdigest(),
                    sec=round(time.monotonic() - start, 2),
                )
        if (j + 1) % 250 == 0 or j + 1 == remaining:
            scores = course.assess(net, dev, t, ((j + 1) // 250) % 2, True)
            passed = scores["first"] >= 0.85 and scores["token"] >= 0.90
            streak = streak + 1 if passed else 0
            log(mix_check=step, t=t, streak=streak, digest=h.hexdigest(), **scores)
            if t < 8192 and step >= promotes[t] and j + 1 < remaining:
                if streak >= 2:
                    lm50.assess(net, test, step, "curve", 16)
                    lm50.save(net, f"identity-mixed-{t}")
                    log(mix_promote=step, previous=t, next_t=t * 2)
                    t *= 2
                    streak = 0
                else:
                    log(delayed=step, phase="mixed", length=t, planned=promotes[t])
                    paired = False
            elif (j + 1) % 1000 == 0:
                lm50.assess(net, dev, step)
    lm50.save(net, "identity-mixed-final")
    lm50.assess(net, test, step, "test", 64)
    log(done=tag, step=step, digest=h.hexdigest(), paired=paired, mix_last=t)


def test(card):
    import eval35
    from eval48 import Adapter

    setup(int(card))
    rows = records(root / "mixed.log")
    assert rows[-1].get("done") == tag and rows[-1]["step"] == 14100
    path = root / "identity-mixed-final.pt"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == next(r["sha"] for r in rows if r.get("saved") == path.name)
    net = ResidualStack(tag, seed)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net = net.eval().npu().activate()
    log(loaded=tag, sha=sha)
    eval35.root = root
    eval35.load = lambda *a, **kw: Adapter(net)
    eval35.run(card, "sparse", tag, "test")


if __name__ == "__main__":
    {"copy": copy_course, "mixed": mixed, "test": test}[sys.argv[1]](sys.argv[2])
