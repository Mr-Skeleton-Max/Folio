import ctypes as C
from pathlib import Path
import torch
import numpy as np
import tape53, geometry53, ooc53
from compact53 import Frontier
from matched53 import resident
from contextlib import contextmanager


def rows():
    f = C.CDLL(str(Path(__file__).with_name("lib54.so"))).fast_rows
    f.argtypes = [C.c_void_p] * 3 + [C.c_int] * 2
    f.restype = C.c_int
    return f


@contextmanager
def fast_layout():
    orig = tape53.ordinal, geometry53.Geometry
    tape53.ordinal = rows
    geometry53.Geometry = FastGeometry
    try:
        yield
    finally:
        tape53.ordinal, geometry53.Geometry = orig


def variant(net, x, c, mode):
    with fast_layout():
        if mode == "resident":
            return resident(net, x, c)
        if mode == "basic":
            return ooc53.train_stream(net, x, c, False, Frontier)
        if mode.startswith("move"):
            from transport import once

            return once(net, x, c, *map(int, mode.split("_")[1:]))
        from improve import extra

        return extra(net, x, c, mode)


import math


class FastGeometry:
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
