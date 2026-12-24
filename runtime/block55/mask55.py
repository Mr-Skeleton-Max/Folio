from contextlib import contextmanager
import torch
from engine54 import Stage
import engine54, variants

import numpy as np, math


class LazyGeometry:
    def __init__(self, tape, ledger):
        n, s = tape.n, tape.s
        u = 512
        j = np.arange(s, s + n)
        prev = tape.live[s] if ledger else np.arange(max(0, s - 64), s)
        self.prev = prev
        keys = np.concatenate([prev, j])
        ends = tape.ends[keys] if ledger else keys + 64
        starts = j[::u]
        groups = [
            np.flatnonzero((keys < start + u) & (ends >= start)) for start in starts
        ]
        width = math.ceil(max(map(len, groups)) / 64) * 64
        ix = np.zeros((len(groups), width), np.int64)
        usable = np.zeros_like(ix, dtype=bool)
        for i, g in enumerate(groups):
            ix[i, : len(g)] = g
            usable[i, : len(g)] = True
        off = torch.from_numpy(ix).to(tape.tau.device, non_blocking=True)
        self.flat = off.flatten()
        self.width = width
        at = torch.from_numpy(j).to(tape.tau.device, non_blocking=True)
        old = torch.from_numpy(keys[ix]).to(tape.tau.device, non_blocking=True)
        last = torch.from_numpy(np.where(usable, ends[ix], -1)).to(
            tape.tau.device, non_blocking=True
        )
        queries = at.view(-1, u, 1)
        self.mask = (
            (old.float()[:, None] > queries.float())
            | (last.float()[:, None] < queries.float())
        )[:, None]
        if torch.is_grad_enabled() and hasattr(tape, "bus"):
            # Each new Ledger tile precedes the local geometry. No address from
            # a recycled mask allocation should be recognized in the new tile.
            if ledger:
                tape.bus.masks.clear()
            tape.bus.masks[(self.mask.data_ptr(), self.mask.shape)] = (
                old.float(),
                last.float(),
                queries.float(),
            )
        tau = 64.0 * 8.0 ** (torch.arange(4) / 3.0)
        self.right = torch.exp2(
            (old - at[511::512, None]).clamp_max(0).float()[..., None]
            / tau.to(tape.tau.device, non_blocking=True)
        ).bfloat16()[..., None]
        scale = 1.0
        if ledger:
            # Count the positions present at the start of each 64-row group.
            lost = (ends + 64) // 64 - s // 64
            expired = np.bincount(
                lost.clip(0, n // 64), minlength=n // 64 + 1
            ).cumsum()[:-1]
            count = len(prev) + np.arange(64, n + 1, 64) - expired
            scale = (
                (
                    torch.from_numpy(count)
                    .float()
                    .to(tape.tau.device, non_blocking=True)
                    .log()
                    / math.log(2048)
                )
                .clamp_min(1)
                .repeat_interleave(64)[:, None]
            )
        self.scale = scale.bfloat16()[None, :, :, None] if ledger else None
        left = torch.exp2((511 - torch.arange(n).remainder(512))[:, None] / tau).to(
            tape.tau.device, non_blocking=True
        )
        self.left = (left * scale).bfloat16()[None, :, :, None]
        self.cs = tape.common["cs"]


class MaskStage(Stage):
    def __init__(self, *args):
        super().__init__(*args)
        self.masks = {}

    def pack(self, x):
        if x.dtype == torch.bool and (x.data_ptr(), x.shape) in self.masks:
            return ("visibility", self.masks[x.data_ptr(), x.shape])
        return super().pack(x)

    def unpack(self, r):
        if isinstance(r, tuple) and r[0] == "visibility":
            lo, hi, q = r[1]
            return ((lo[:, None] > q) | (hi[:, None] < q))[:, None]
        return super().unpack(r)


@contextmanager
def setting(style):
    old = engine54.Stage, variants.FastGeometry
    try:
        if "v" in style:
            engine54.Stage = MaskStage
            variants.FastGeometry = LazyGeometry
        if "p" in style:
            from pages55 import Pages
            from burst55 import Burst

            parent = Burst if "b" in style else Pages

            class Selected(parent):
                pack_out = "d" in style
                width = 48 if "s" in style else 96

            engine54.Stage = Selected
        yield
    finally:
        engine54.Stage, variants.FastGeometry = old
