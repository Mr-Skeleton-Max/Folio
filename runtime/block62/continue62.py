"""Matched task updates from the frozen language model, with or without PG19 replay."""

from pathlib import Path
import sys, time, json, hashlib
import numpy as np
import torch
from measure import (
    setup,
    model,
    log,
    packed,
    meta,
    data,
    draw,
    sample,
    root,
    task_loss,
    tiled_loss,
    optimizer,
    course,
    assess,
    sha,
    evaluate,
)
from lm60 import atomic_save

stages = [("copy", t) for t in course.lengths] + [
    ("mixed", t) for t in course.lengths[2:]
]
tasks = ("copy", "update", "copy", "many")


def train(card, arm, folder, mode="start"):
    assert arm in ("joint", "task") and mode in ("start", "resume")
    base = root / folder
    dst = base / arm
    if mode == "start":
        dst.mkdir()
    setup(int(card))
    net = model("lm")
    opt = optimizer(net)
    dev = packed("dev.bin", meta)
    tr = np.concatenate([packed(f"train{i:02}.bin", meta) for i in range(14, 20)])
    q = torch.arange(8191)
    step = stage = j = streak = 0
    chain = bytes(32)
    ck = dst / "resume.pt"
    joint = arm == "joint"
    signature = dict(
        arm=arm,
        engine=sha(Path(__file__).read_bytes()),
        measure=sha((root / "measure.py").read_bytes()),
        data=sha((data / "manifest.json").read_bytes()),
    )
    if mode == "resume":
        state = torch.load(ck, map_location="cpu", weights_only=True)
        assert state["signature"] == signature
        step, stage, j, streak, chain = state["progress"]
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["cpu"])
        torch.npu.set_rng_state(state["npu"])
        del state
    log(start=step, card=card, **signature)
    t0 = time.time()
    last_shard = None
    batch = []

    def save(label):
        path = dst / (label + ".pt")
        atomic_save(net.state_dict(), path)
        log(saved=path.name, step=step, sha=sha(path.read_bytes()))

    while stage < len(stages):
        phase, t = stages[stage]
        wide = phase == "mixed"
        last = stage == len(stages) - 1
        check = 250 if wide else 125
        task = tasks[j % 4] if wide else "copy"
        j += 1
        step += 1
        rng = np.random.default_rng([623501, stage, j])
        example = (
            draw(tr, rng, t, wide=wide)
            if task == "copy"
            else sample(tr, rng, t, 8192 // t, task)
        )
        h = hashlib.sha256(chain)
        for a in example[:3]:
            h.update(a.tobytes())
        chain = h.digest()
        lr = (
            0.0002
            * min(1, step / 100)
            * (max(0.15, min(1, (5001 - j) / 1500)) if last else 1)
        )
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=False)
        net.explore = 2 if step <= 250 else 1 if step <= 500 else 0
        qa = task_loss(net, t, example)
        qa.backward()
        net.explore = 0
        lm = qa.new_zeros(())
        if joint:
            shard, pos = divmod((step - 1) % (14 * 2048), 2048)
            if shard != last_shard:
                raw = packed(f"train{shard:02}.bin", meta)
                last_shard = shard
            ids = torch.from_numpy(raw[pos].astype(np.int64))[None]
            lm = tiled_loss(net, ids, q, ids[:, 1:])
            lm.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        batch.append(torch.stack([qa.detach(), lm.detach(), grad.detach()]))
        del qa, lm, grad
        if j % 25 == 0 or j in (1, 5):
            v = torch.stack(batch).cpu().numpy()
            assert np.isfinite(v).all() and v[:, 2].min() > 0
            log(
                step=step,
                phase=phase,
                t=t,
                local=j,
                lr=lr,
                qa=float(v[:, 0].mean()),
                lm=float(v[:, 1].mean()) if joint else None,
                grad=float(v[:, 2].mean()),
                digest=chain.hex(),
                wall=round(time.time() - t0, 2),
            )
            batch.clear()
        if j % check:
            continue
        scores = course.assess(net, dev, t, (j // check) % 2, wide)
        passed = scores["first"] >= 0.85 and scores["token"] >= 0.90
        streak = streak + 1 if passed else 0
        ready = streak >= 2
        log(gate=step, phase=phase, t=t, local=j, streak=streak, **scores)
        if not last:
            gate = base / "gates"
            key = f"{stage}-{step}"
            course.output(
                gate / f"{arm}-{key}.json", dict(digest=chain.hex(), ready=ready)
            )
            other = "task" if joint else "joint"
            peer = gate / f"{other}-{key}.json"
            start = time.time()
            while not peer.exists():
                if time.time() - start > 1200:
                    raise TimeoutError(peer)
                time.sleep(2)
            match = json.loads(peer.read_text())
            assert match["digest"] == chain.hex()
            advance = ready and match["ready"]
        else:
            advance = j >= 5000
        if advance or step % 1000 == 0 or step == 125:
            assess(net, step)
        elif step % 250 == 0:
            evaluate(net, dev[:8], step, "dev", True)
        if advance:
            log(promote=step, phase=phase, t=t, digest=chain.hex(), passed=ready)
            save(f"{phase}-{t}")
            stage += 1
            j = streak = 0
        elif last and j in (1000, 2500, 4000):
            save(f"mixed-8192-at-{j}")
        if advance or step % 250 == 0 or step == 125:
            atomic_save(
                dict(
                    signature=signature,
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    progress=(step, stage, j, streak, chain),
                    cpu=torch.get_rng_state(),
                    npu=torch.npu.get_rng_state(),
                ),
                ck,
            )
            log(checkpoint=step)
        if not advance and not last and j >= 3000:
            save("held")
            log(held=step, phase=phase, t=t)
            break
    assess(net, step, True)
    log(done=arm, step=step, digest=chain.hex(), complete=stage == len(stages))


if __name__ == "__main__":
    train(*sys.argv[1:])
