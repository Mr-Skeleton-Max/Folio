"""Paired 8K retrieval with 64K continuous versus eight reset 8K LM segments per update."""

import sys, time, json, hashlib
import numpy as np
from measure import (
    setup,
    model,
    sources,
    meta,
    packed,
    log,
    sha,
    optimizer,
    task_loss,
    tiled_loss,
    draw,
    sample,
)
from lm60 import atomic_save, torch, Path
from engine59 import backward_stream
from common63 import weight, digest

card, arm = sys.argv[1:]
assert arm in ("reset", "long")
setup(int(card))
torch.manual_seed(643501)
sources["joint"] = (str(weight), digest)
net = model("joint")
net.train()
opt = optimizer(net)
root = Path("block64")
dst = root / arm
dst.mkdir()
plan = json.loads((root / "order.json").read_text())
assert len(plan) == len({r["book"] for r in plan}) == 64
raw = np.concatenate([packed(f"train{i:02}.bin", meta) for i in range(20)])
tr = raw[14 * 2048 :]
assert raw.shape == (40960, 8192)
h = hashlib.sha256()
q = torch.arange(8191)
t0 = time.time()
log(
    arm=arm,
    plan=sha((root / "order.json").read_bytes()),
    code=sha(Path(__file__).read_bytes()),
)
for i, r in enumerate(plan, 1):
    for ix, s in r["parts"]:
        assert sha(raw[ix].data) == s
    x = raw[[i0 for i0, _ in r["parts"]]].astype(np.int64)
    h.update(x.data)
    task = ("copy", "update", "copy", "many")[(i - 1) % 4]
    rng = np.random.default_rng([643501, i])
    example = (
        draw(tr, rng, 8192, wide=True)
        if task == "copy"
        else sample(tr, rng, 8192, 1, task)
    )
    for a in example[:3]:
        h.update(a.tobytes())
    lr = 3e-5 * min(1, i / 4)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=False)
    ids = torch.from_numpy(x)
    if arm == "long":
        lm, tape = backward_stream(net, ids.flatten(), mode="priority")
        assert tape.stats["prefix"] == 32768
        del tape
    else:
        lm = 0.0
        for z in ids:
            v = tiled_loss(net, z[None], q, z[None, 1:]) / 8
            v.backward()
            lm += float(v.detach())
            del v
    qa = task_loss(net, 8192, example)
    qa.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
    assert np.isfinite([lm, float(qa.detach()), norm]).all() and norm > 0
    opt.step()
    log(
        step=i,
        arm=arm,
        digest=h.hexdigest(),
        lm=float(lm),
        qa=float(qa.detach()),
        task=task,
        grad=norm,
        lr=lr,
        seconds=round(time.time() - t0, 2),
    )
    del qa
    if i in (16, 64):
        path = dst / f"step{i}.pt"
        atomic_save(net.state_dict(), path)
        log(saved=path.name, arm=arm, sha=sha(path.read_bytes()))
log(done=arm)
