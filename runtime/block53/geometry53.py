"""Train with a bounded working set. Gather the union of live Ledger entries per tile."""

import math
import numpy as np
import torch
import torch_npu
from rotate44 import Rotate as NativeRotate, pack
from fusion35 import Inclusive
from torch.nn import functional as F


class Rotate:
    @staticmethod
    def apply(x, cs):
        # rotate44 encodes length in 16 bits. Slice coefficients at the
        # same absolute positions, including in the autograd transpose.
        if x.shape[1] <= 32768:
            return NativeRotate.apply(x, cs)
        assert x.shape[1] == cs.shape[1]
        return torch.cat(
            [
                NativeRotate.apply(part, coeff.contiguous())
                for part, coeff in zip(x.split(32768, 1), cs.split(32768, 1))
            ],
            dim=1,
        )


class Geometry:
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
        self.mask = ((old[:, None] > queries) | (last[:, None] < queries))[:, None]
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


class History:
    def __init__(self, tape, i):
        self.tape = tape
        self.i = i
        typ = i == 1
        if typ not in tape.common:
            tape.common[typ] = Geometry(tape, typ)
        self.geom = tape.common[typ]

    def apply(self, q, k, v):
        g = self.geom
        tape = self.tape
        n = tape.n
        qc, qp = Rotate.apply(q, g.cs).chunk(2, -1)
        if g.scale is not None:
            qc = qc * g.scale
        qq = torch.cat((qc, qp * g.left), -1).view(-1, 512, 256)
        kv = torch.cat((Rotate.apply(k, g.cs), v), -1).reshape(n, 512)
        tape.put(self.i, kv if self.i == 1 else kv[-64:], tail=self.i != 1)
        if len(g.prev):
            old = tape.get(self.i, g.prev if self.i == 1 else None)
            kv = torch.cat((old, kv), 0)
        rows = kv.index_select(0, g.flat).view(-1, g.width, 4, 128)
        kc, kp, val = rows.split((32, 32, 64), -1)
        kk = torch.cat((kc, kp * g.right), -1).view(-1, g.width, 256)
        vv = val.contiguous().view(-1, g.width, 256)
        y = torch_npu.npu_fusion_attention(
            qq,
            kk,
            vv,
            4,
            "BSH",
            atten_mask=g.mask,
            scale=0.125,
            keep_prob=1.0,
            sparse_mode=1,
            inner_precise=1,
        )[0]
        return y.view_as(q)


def scan(tape, first, hist):
    # Parallel affine scans within a tile. Carry only the previous occurrence
    # of each touched symbol. The write gate consumes the pre-update statistics.
    n, s = tape.n, tape.s
    if "order" not in tape.common:
        tokens = tape.raw[s : s + n].numpy()
        order = np.argsort(tokens, kind="stable")
        prev = tape.prev[s : s + n][order]
        valid = prev >= s
        take = np.flatnonzero((prev >= 0) & ~valid)
        tape.common["order"] = (
            torch.from_numpy(order).to(tape.tau.device, non_blocking=True),
            torch.from_numpy(np.argsort(order)).to(tape.tau.device, non_blocking=True),
            torch.from_numpy(valid).to(tape.tau.device, non_blocking=True)[
                :, None, None
            ],
            take,
            prev[take],
        )
    order, undo, ok, take, oldids = tape.common["order"]
    matrix = getattr(tape, "matrix_replay", False)
    if matrix:
        from kernels.ascend.train.state import _Order, _write
        from kernels.ascend.train.stream_matrix import Inclusive as FastScan

        v = _Order.apply(hist[0], order, undo)
    else:
        v = hist[0].index_select(0, order)
    if matrix == "direct" and tape.length == n == 32768:
        from kernels.ascend.train.state import _Previous

        same = ok.float()
        m = _Previous.apply(v, first.rate(), same)
        trace = _Previous.apply(v, _write(first, v, m), same)
        return tape.normalize(
            _Order.apply(trace[:, 0], undo, order)[None], dim=-1, eps=1e-5
        )
    init = v.new_zeros((n, 480))
    if len(take):
        init = init.index_copy(
            0,
            tape.upload(torch.from_numpy(take)),
            tape.get("state", oldids),
        )

    def prior(rate, previous):
        if matrix == "direct":
            from kernels.ascend.train.state import Carried

            return Carried.apply(v, rate, ok.float(), previous)
        a = 1 - rate
        b = rate * v[:, None] + a * previous
        y = (
            FastScan.apply(a * ok, b)
            if matrix
            else Inclusive.apply(a * ok, b, (n - 1).bit_length())
        )
        before = F.pad(y[:-1], (0, 0, 0, 0, 1, 0)) * ok + previous
        return before, y

    init = init.view(n, 5, 96)
    m, mout = prior(first.rate(), init[:, :4])
    trace, tout = prior(
        _write(first, v, m) if matrix else first.write(v, m), init[:, 4:]
    )
    if matrix:
        if s + n < tape.length:
            tape.put("state", _Order.apply(torch.cat((mout, tout), 1), undo, order))
        return tape.normalize(
            _Order.apply(trace[:, 0], undo, order)[None], dim=-1, eps=1e-5
        )
    tape.put("state", torch.cat((mout, tout), 1).index_select(0, undo))
    return F.normalize(trace[:, 0].index_select(0, undo)[None], dim=-1, eps=1e-5)


def begin(tape, s, reverse):
    tape.begin(s, reverse)
    tape.common["cs"] = pack(torch.arange(s, s + tape.n)).to(
        tape.tau.device, non_blocking=True
    )
