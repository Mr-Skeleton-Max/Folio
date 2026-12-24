"""Match the double run, including its curriculum lengths and optimizer reset."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import course
from train import draw
from task import corpus
from data35 import sample
from replay import log
from stack import optimizer, setup
from lm50 import root, Full, seed, assess, save


def records(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.startswith("{")
    ]


past = records(Path("block48/pair2/double-sparse.log"))
stages = {r["step"]: r["stage"] for r in past if "stage" in r}
promote = {r["mix_promote"]: r["next_t"] for r in past if "mix_promote" in r}
checks = {
    r.get("step", r.get("check", r.get("mix_check"))): r["digest"]
    for r in past
    if "digest" in r
}
assert (
    max(stages) == 5750 and past[-1]["step"] == 14100 and past[-1]["done"] == "double"
)
course.draw = draw


def copy_course(card):
    # Reuse the original training code up to the second optimizer creation.
    course.root = root
    course.build = lambda kind, seed: Full(12, seed)

    def gate(folder, kind, i, digest, ready):
        assert checks[i] == digest
        if i in stages:
            assert ready, ("full12 behind scheduled gate", i)
            return True
        return False

    class StopAfterCopy(Exception):
        pass

    def first_optimizer(net):
        if (root / "full12-dense-8192.pt").exists():
            raise StopAfterCopy
        log(params=sum(p.numel() for p in net.parameters()), seed=seed)
        return optimizer(net)

    course.optimizer = first_optimizer
    course.barrier = gate
    assert not (root / "full12-dense-8192.pt").exists()
    try:
        course.run(card, "dense", "full12")
    except StopAfterCopy:
        log(copy_done=max(stages))
    else:
        raise RuntimeError("copy gate not cleared")


def mixed(card):
    setup(int(card))
    tr, dev, test = [corpus("../" + s) for s in ("train", "crossbooks", "nightbooks")]
    rng = np.random.default_rng(363501)
    h = hashlib.sha256()
    log1 = records(root / "full12-copy.log")
    assert log1[-1]["copy_done"] == max(stages)
    path = root / "full12-dense-8192.pt"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == next(r["sha"] for r in log1 if r.get("saved") == path.name)
    net = Full(12, seed)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net = net.npu()
    net.explore = 0
    opt = optimizer(net)
    step = 0
    for end, t in stages.items():
        for _ in range(step, end):
            for a in draw(tr, rng, t)[:3]:
                h.update(a.tobytes())
        step = end
        assert h.hexdigest() == checks[step]
    log(mix_start=step, source=sha, digest=h.hexdigest())
    assess(net, test, step, "curve", 16)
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
    remaining = course.budget - step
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
        if step in checks:
            assert h.hexdigest() == checks[step], step
        for g in opt.param_groups:
            g["lr"] = (
                0.0005
                * min(1, (j + 1) / 100)
                * max(0.15, min(1, (remaining - j) / (0.30 * remaining)))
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
                and net.final.abs().max() > 0
            )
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
            if step in promote:
                assert streak >= 2, ("full12 behind scheduled mix gate", step)
                assess(net, test, step, "curve", 16)
                t = promote[step]
                log(mix_promote=step, next_t=t)
                streak = 0
            elif (j + 1) % 1000 == 0:
                assess(net, dev, step)
    save(net, "full12-mixed-final")
    assess(net, test, step, "test", 64)
    log(done="full12-mixed", step=step, digest=h.hexdigest())


if __name__ == "__main__":
    {"copy": copy_course, "mixed": mixed}[sys.argv[2]](sys.argv[1])
