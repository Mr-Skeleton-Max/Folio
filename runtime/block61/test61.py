"""Frozen 20x checkpoints, paired final 1024 next-token labels at all prefix lengths."""

import sys, math, time, json, hashlib
from pathlib import Path
import torch, torch_npu
from torch.nn import functional as F
import numpy as np
from stack import setup, norm, linear
from horizon import Layout, pos
from lm50 import Full
from residual51 import ResidualStack
from engine53 import accelerate, training_head
from engine54 import Tiered
import ooc53, overlap, storage54

root = Path("block61")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def emit(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)


class Dense:
    rotate = Layout.rotate

    def __init__(self, t):
        self.t = t
        c, s, tau, mul = pos(t, 4, 64, 512)
        self.c, self.s = [a.view(1, t, 1, 16).bfloat16().npu() for a in (c, s)]
        scale = (
            (torch.arange(64, t + 1, 64).float().log() / math.log(2048))
            .clamp_min(1)
            .repeat_interleave(64)[:, None]
        )
        self.scale = scale[None, :, :, None].bfloat16().npu()
        self.left = (mul * scale)[None, :, :, None].bfloat16().npu()
        self.bs = 16 if t <= 131072 else 4
        # Shapes depend on relative positions within a group of query tiles.
        u = self.bs * 512
        j = torch.arange(1 - t, 1)
        last = torch.arange(512 - u, 1, 512)
        delta = (j[None] - last[:, None]).clamp_max(0)
        self.right = (
            torch.exp2(delta.float()[:, :, None] / tau).bfloat16().npu()[:, :, :, None]
        )
        self.mask = (
            (torch.arange(1 - u, 1)[:, None] < torch.arange(1 - u, 1)[None, :])
            .view(self.bs, 1, 512, u)
            .npu()
        )

    def apply(self, q, k, v):
        qc, qp = q.chunk(2, -1)
        kc, kp = k.chunk(2, -1)
        qq = torch.cat([qc * self.scale, self.rotate(qp) * self.left], -1).view(
            -1, 512, 256
        )
        kp = self.rotate(kp)
        out = []
        b = self.bs
        for i in range(0, len(qq), b):
            e = (i + b) * 512
            kk = torch.cat(
                [kc[:, :e].expand(b, -1, -1, -1), kp[:, :e] * self.right[:, -e:]], -1
            ).reshape(b, e, 256)
            vv = v[:, :e].reshape(1, e, 256).expand(b, -1, -1).contiguous()
            mask = F.pad(self.mask, (i * 512, 0)) if i else self.mask
            out.append(
                torch_npu.npu_fusion_attention(
                    qq[i : i + b],
                    kk,
                    vv,
                    4,
                    "BSH",
                    atten_mask=mask,
                    scale=0.125,
                    keep_prob=1.0,
                    sparse_mode=1,
                    inner_precise=1,
                )[0]
            )
        return torch.cat(out).view_as(q)

    @torch.no_grad()
    def logits(self, net, x):
        h = net.embed(x[None].npu()).bfloat16()
        for layer in net.layers:
            h = layer(h, self)
        return linear(norm(h[0, -1024:], net.final), net.embed).float()


def sparse(net, x, chunk):
    tape = Tiered(x, chunk, len(x))
    # The training forward skips unused final-reader outputs on prefix chunks.
    # Request the terminal reader on the last tile. All parameters are frozen.
    net.train()
    with (
        training_head(net, True),
        overlap.execute(),
        storage54.compact(net, "cmt"),
        torch.no_grad(),
    ):
        net.eval()
        for s in range(0, len(x), chunk):
            ooc53.begin(tape, s, False)
            raw = x[s : s + chunk].npu()[None]
            tape.block = 0
            bridge, skip = ooc53.block(tape, net.lower, raw)
            tape.block = 1
            with torch.set_grad_enabled(s + chunk == len(x)):
                h = ooc53.block(tape, net.upper, raw, bridge, skip)
            torch.npu.synchronize()
        v = net.upper.net.embed.weight
        w = torch.cat(
            [0.16 * F.normalize(v[:, :64].float(), dim=-1), v[:, 64:]], -1
        ).bfloat16()
        return F.linear(h[0, -1024:], w).float()


def metrics(z, y):
    assert z.shape == (1024, 32000)
    loss = F.cross_entropy(z, y, reduction="none").cpu().double()
    assert torch.isfinite(loss).all()
    return float(loss.mean()), int((z.argmax(-1) == y).sum())


def run(card, arm, lo="8", hi="1024"):
    setup(int(card))
    u4 = arm == "u4"
    assert arm in ("full12", "u4")
    p = Path("block60/exp1") / arm / "lm-40960.pt"
    digest = sha(p.read_bytes())
    assert digest in (root / "weights.csv").read_text()
    net = ResidualStack("identity", 3501) if u4 else Full(12, 3501)
    net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    net = net.npu().requires_grad_(False)
    if u4:
        accelerate(net.activate())
    net.explore = 0
    net.eval()
    meta = json.loads((root / "books.json").read_text())
    data = (root / "books.bin").read_bytes()
    assert sha(data) == meta["sha"]
    ids = np.frombuffer(data, dtype="<u2")
    emit(
        arm=arm,
        weights=digest,
        data=meta["sha"],
        source=sha(Path(__file__).read_bytes()),
    )
    rows = sorted(meta["books"], key=lambda r: -r["n"])
    t0 = time.time()
    for k in [8, 16, 32, 64, 128, 256, 512, 1024]:
        if k != 8 and not int(lo) <= k <= int(hi):
            continue
        n = k * 1024
        layout = None if u4 else Dense(n)
        losses = []
        for i, r in enumerate(rows):
            if r["n"] < n:
                break
            end = r["offset"] + r["n"]
            pair = ids[end - n : end + 1].astype(np.int64)
            x = torch.from_numpy(pair[:-1].copy())
            y = torch.from_numpy(pair[-1024:]).npu()
            t = time.time()
            z = sparse(net, x, min(16384, n)) if u4 else layout.logits(net, x)
            loss, acc = metrics(z, y)
            if k == 8 and i < 3:
                with torch.no_grad():
                    ref = net(x[None], torch.arange(n - 1024, n))[0][0]
                    v, a = metrics(ref, y)
                emit(
                    check=r["book"],
                    reference=v,
                    observed=loss,
                    agree=int((z.argmax(-1) == ref.argmax(-1)).sum()),
                )
                assert abs(loss - v) < 0.005
                if u4:
                    v2, a2 = metrics(sparse(net, x, 4096), y)
                    emit(split=r["book"], reference=v, observed=v2)
                    assert abs(v - v2) < 0.005
            if k < int(lo):
                if i == 2:
                    break
                continue
            emit(
                book=r["book"],
                k=k,
                target=sha(pair[-1024:].data),
                loss=loss,
                hits=acc,
                sec=round(time.time() - t, 3),
            )
            losses.append(loss)
        if losses:
            emit(
                finished=k,
                count=len(losses),
                ppl=math.exp(np.mean(losses)),
                elapsed=round(time.time() - t0, 2),
            )
    emit(done=arm)


if __name__ == "__main__":
    run(*sys.argv[1:])
