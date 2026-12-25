"""Paired 8K language-only training, full next-token labels and bounded checkpoint count."""

from pathlib import Path
import json, math, os, hashlib, sys, time
import numpy as np
import torch
from torch.nn import functional as F
from stack import setup, optimizer
from residual51 import ResidualStack
from lm50 import Full
from engine53 import accelerate, loss as tiled_loss
from replay import log

base = Path("block60")
data = base / "data"
total = 40960
milestones = (4096, 10240, 20480, 30720, total)
seed = 3501


def sha(b):
    return hashlib.sha256(b).hexdigest()


def packed(name, meta):
    path = data / name
    buf = path.read_bytes()
    if sha(buf) != meta["files"][name]:
        raise ValueError("bad corpus shard " + name)
    return np.frombuffer(buf, dtype="<u2").reshape(-1, 8192)


def atomic_save(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(net, rows, step, split, sparse):
    old = net.explore
    net.eval()
    net.explore = 0
    net._projection_key = None
    q = torch.arange(8191)
    stats = []
    for row in rows:
        ids = torch.from_numpy(row.astype(np.int64))[None]
        logits = net(ids, q)[0][0]
        y = ids[0, 1:].npu()
        assert logits.shape == (8191, 32000)
        stats.append(
            torch.stack(
                [
                    F.cross_entropy(logits.float(), y),
                    (logits.argmax(-1) == y).float().mean(),
                ]
            )
        )
        del logits
    a = torch.stack(stats).double().cpu().numpy()
    assert np.isfinite(a).all()
    log(
        panel=split,
        step=step,
        books=len(rows),
        sha=sha(rows.data),
        labels=len(rows) * 8191,
        ppl=math.exp(a[:, 0].mean()),
        acc=float(a[:, 1].mean()),
        nll=a[:, 0].tolist(),
    )
    net.train()
    net.explore = old


def run(card, arm, folder, action, until=None):
    sparse = arm == "u4"
    assert arm in ("u4", "full12")
    pilot = action == "pilot"
    if until is not None:
        # Pause at an ordinary resume point without rescaling the LR schedule.
        until = int(until)
        if pilot or not 0 < until <= total or until % 1024:
            raise ValueError("use a multiple of 1024 up to 40960 with fresh or resume")
    setup(int(card))
    torch.manual_seed(seed)
    meta_raw = (data / "manifest.json").read_bytes()
    meta = json.loads(meta_raw)
    dest = base / folder / arm
    if action == "resume":
        assert (dest / "resume.pt").exists()
    else:
        dest.mkdir(parents=True, exist_ok=False)
    net = ResidualStack("identity", seed) if sparse else Full(12, seed)
    count = sum(p.numel() for p in net.parameters())
    assert count == (16575398 if sparse else 16654080)
    initial = hashlib.sha256()
    for p in net.parameters():
        initial.update(p.detach().numpy().tobytes())
    net = net.npu()
    if sparse:
        accelerate(net.activate())
    net.explore = 0
    mode = os.environ.get("FOLIO_FAST_TRAIN", "0")
    optimized = mode in ("1", "2", "3")
    if optimized:
        from kernels.ascend.train.resident import objective

        fast_loss = objective(net, full=not sparse, deep=mode == "2", tiled=mode == "3")
    opt = optimizer(net)
    dev = packed("dev.bin", meta)
    assert dev.shape == (32, 8192)
    signature = dict(
        arm=arm,
        seed=seed,
        params=count,
        initial=initial.hexdigest(),
        manifest=sha(meta_raw),
        source=sha(Path(__file__).read_bytes()),
        steps=total,
    )
    if optimized:
        signature["fast_train"] = int(mode) if mode != "1" else True
    last = 0
    h = hashlib.sha256()
    if action == "resume":
        ck = torch.load(dest / "resume.pt", map_location="cpu", weights_only=True)
        assert signature == ck["signature"]
        last = ck["step"]
        net.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"])
        torch.npu.set_rng_state(ck["npu_rng"])
        for j in range((last + 2047) // 2048):
            h.update(
                packed(f"train{j:02}.bin", meta)[: min(2048, last - j * 2048)].data
            )
        assert h.hexdigest() == ck["digest"]
        del ck
    if until is not None and until <= last:
        raise ValueError("stop step must be after the checkpoint")
    log(start=last, card=card, pilot=pilot, **signature)
    q = torch.arange(8191)
    train_time = 0.0
    start = time.monotonic()
    acc = []
    batch_start = last
    for i in range(last + 1, (4 if pilot else total) + 1):
        j, pos = divmod(i - 1, 2048)
        if not pos or i == last + 1:
            rows = packed(f"train{j:02}.bin", meta)
            assert rows.shape == (2048, 8192)
        h.update(rows[pos].data)
        raw = torch.from_numpy(rows[pos].astype(np.int64))[None]
        lr = (
            0.0005
            * min(1, i / 1000)
            * max(0.15, min(1, (total - i + 1) / (0.3 * total)))
        )
        for group in opt.param_groups:
            group["lr"] = lr
        net.explore = (
            (
                (2, 1, 0, 0)[i - 1]
                if pilot
                else (2 if i <= 500 else 1 if i <= 1250 else 0)
            )
            if sparse
            else 0
        )
        if not acc:
            torch.npu.synchronize()
            tick = time.monotonic()
        opt.zero_grad(set_to_none=False)
        if optimized:
            z = fast_loss(raw[0])
        elif sparse:
            z = tiled_loss(net, raw, q, raw[:, 1:])
        else:
            z = F.cross_entropy(net(raw, q)[0][0], raw[0, 1:].npu())
        z.backward()
        grad = (
            opt.clip_grad_norm_fused_(1.0)
            if optimized
            else torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        )
        opt.step()
        acc.append(torch.stack((z.detach(), grad.detach())))
        del z
        if (
            pilot
            or i % 50 == 0
            or i % 1024 == 0
            or i in milestones
            or i in (1, 2, 10, 501, 1251)
        ):
            torch.npu.synchronize()
            dt = time.monotonic() - tick
            train_time += dt
            a = torch.stack(acc).float().cpu().numpy()
            if not np.isfinite(a).all() or a[:, 1].min() <= 0:
                raise FloatingPointError(f"nonfinite or zero gradient at {i}")
            log(
                step=i,
                count=i - batch_start,
                loss=float(a[:, 0].mean()),
                grad=float(a[:, 1].mean()),
                lr=lr,
                explore=net.explore,
                labels=i * 8191,
                digest=h.hexdigest(),
                tps=round(len(acc) * 8192 / dt),
                train_s=round(train_time, 3),
                wall_s=round(time.monotonic() - start, 3),
                peak_mib=torch.npu.max_memory_allocated() // 2**20,
            )
            acc.clear()
            batch_start = i
        if (
            (pilot and i == 4)
            or i in milestones
            or i % 1024 == 0
            or i in (100, 500, 1250)
        ):
            evaluate(net, dev[:2] if pilot else dev, i, "dev", sparse)
        if i % 1024 == 0 or i in milestones or i == 100 or (pilot and i == 4):
            state = net.state_dict()
            atomic_save(
                dict(
                    signature=signature,
                    step=i,
                    weights=state,
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    npu_rng=torch.npu.get_rng_state(),
                    digest=h.hexdigest(),
                ),
                dest / "resume.pt",
            )
            log(checkpoint=i, bytes=(dest / "resume.pt").stat().st_size)
            if i in milestones:
                path = dest / f"lm-{i}.pt"
                atomic_save(state, path)
                log(saved=path.name, sha=sha(path.read_bytes()))
            if i == until and i < total:
                log(paused=arm, step=i, digest=h.hexdigest())
                return
    if not pilot:
        assert h.hexdigest() == (data / "verified.sha256").read_text().strip()
        evaluate(net, packed("test.bin", meta), total, "test", sparse)
    log(
        done=arm,
        step=4 if pilot else total,
        digest=h.hexdigest(),
        wall_s=time.monotonic() - start,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
