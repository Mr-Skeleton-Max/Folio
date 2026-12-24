"""Ascend implementation of Ledger split-horizon scores, with CPU numerical reference."""

import math

import torch

try:
    from pte.visibility import dense_reference, expiry
except ImportError:
    from visibility import dense_reference, expiry


# A/B pin the first occurrence and retain one/two recent ones. T/R only keep recency.
RETENTION = {"A": (True, 1), "B": (True, 2), "T": (False, 2), "R": (False, 3)}


def retention_expiry(ids, kind, w):
    pin, k = RETENTION[kind]
    t = ids.size(1)
    tokens, order = ids.sort(dim=1, stable=True)
    ends = torch.full_like(order, t - 1)
    # Read before writing: a position survives through its k-th subsequent occurrence.
    ends[:, :-k] = torch.where(
        tokens[:, :-k] == tokens[:, k:], order[:, k:], t - 1
    )
    if pin:
        ends[:, 0] = t - 1
        ends[:, 1:].masked_fill_(tokens[:, 1:] != tokens[:, :-1], t - 1)
    deadlines = torch.maximum(ends, (order + w).clamp_max(t - 1))
    return ends.scatter_(1, order, deadlines)


def mask_and_scale(ids, kind, w, early=None, early_distance=8):
    b, t = ids.shape
    assert ids.device.type == "cpu" and t % 64 == 0
    if kind == "L":
        ends = expiry(ids, w)
    elif kind in RETENTION:
        ends = retention_expiry(ids, kind, w)
    elif kind == "C":
        # Evict the same number of keys at every step, but always evict the oldest.
        # Sorting expiry times assigns the earliest deadline to the earliest key.
        ends = expiry(ids, w).sort(dim=1).values
    elif kind == "W":
        ends = (torch.arange(t) + w).clamp_max(t - 1).expand(b, -1)
    elif kind == "F":
        ends = torch.full((b, t), t - 1)
    else:
        raise ValueError(kind)
    if early is not None:
        assert kind in ("L", "W") and early.shape == ids.shape and 1 <= early_distance <= w
        ends = torch.where(early, torch.minimum(ends, torch.arange(t) + early_distance), ends)
    # Count the exact union of eligible keys for each original 64-query tile.
    starts = torch.arange(0, t, 64)
    lost = (ends + 1 + 63) // 64
    bins = torch.zeros(b, t // 64 + 1, dtype=torch.long)
    bins.scatter_add_(1, lost, torch.ones_like(lost))
    count = starts + 64 - bins.cumsum(1)[:, :-1]
    logn = (count.float().log() / math.log(2048)).clamp_min(1).repeat_interleave(64, 1)
    return ends, logn


def plan(ids, kind, w, tile=512, compact=True, early=None, early_distance=8):
    # Precompute indices and the exact per-row expiry mask once per batch, reusing all layers.
    b, t = ids.shape
    ends, scale = mask_and_scale(ids, kind, w, early, early_distance)
    u = min(tile, t)
    assert t % u == 0
    g = t // u
    j = torch.arange(t)
    starts = torch.arange(0, t, u)
    if compact and g > 1:
        valid = (j[None, None, :] < (starts + u)[None, :, None]) & (ends[:, None, :] >= starts[None, :, None])
        count = valid.sum(-1)
        n = min(t, math.ceil(count.max().item() / 64) * 64)
        keys = torch.where(valid, j, t).sort(-1).values[:, :, :n]
        ok = keys < t
        keys = keys.clamp_max(t - 1)
        flat = (keys + torch.arange(b)[:, None, None] * t).flatten()
        exp = ends.reshape(-1)[flat].reshape_as(keys)
        exp = torch.where(ok, exp, -1)
    else:
        n = t
        flat = None
        keys = j.expand(b, g, -1)
        exp = ends[:, None].expand(-1, g, -1)
    rows = j.reshape(1, g, u, 1)
    blocked = (keys[:, :, None, :] > rows) | (exp[:, :, None, :] < rows)
    delta = (keys - (starts + u - 1)[None, :, None]).clamp_max(0)
    return dict(
        mask=blocked.reshape(b * g, 1, u, n).contiguous(),
        flat=flat,
        delta=delta.reshape(b * g, n),
        scale=scale,
    )


def pos(t, h, d, tile):
    x = torch.arange(t)
    theta = x[:, None] / (100000.0 ** (torch.arange(0, d // 2, 2) / (d // 2)))[None]
    tau = 64.0 * 8.0 ** (torch.arange(h) / max(h - 1, 1))
    # Last row of each tile is the common origin; visible i,j give 2**((j-i)/tau).
    qmul = torch.exp2((tile - 1 - x.remainder(tile))[:, None] / tau)
    return theta.cos(), theta.sin(), tau, qmul


class Layout:
    def __init__(self, packed, h, d, device, dtype=torch.bfloat16):
        self.dev = device
        self.mask = packed["mask"].to(device, non_blocking=True)
        self.flat = packed["flat"]
        if self.flat is not None:
            self.flat = self.flat.to(device, non_blocking=True)
        b, t = packed["scale"].shape
        bg, _, u, n = self.mask.shape
        self.b, self.t, self.h, self.d, self.u, self.n = b, t, h, d, u, n
        c, s, tau, qmul = pos(t, h, d, u)
        self.c = c.reshape(1, t, 1, -1).to(device, dtype)
        self.s = s.reshape(1, t, 1, -1).to(device, dtype)
        # Expand the diagonal factors across content and positional channels.
        scale = packed["scale"][:, :, None]
        left = (qmul[None] * scale).to(device, dtype)
        right = torch.exp2(packed["delta"].float()[:, :, None] / tau).to(device, dtype)
        self.left = left.unsqueeze(-1)
        self.right = right.unsqueeze(-1)
        self.scale = scale.unsqueeze(-1).to(device, dtype) if t > 2048 else None

    def rotate(self, x):
        a, b = x.chunk(2, -1)
        return torch.cat((a * self.c - b * self.s, a * self.s + b * self.c), -1)

    def select(self, z):
        b, t, h, d, u, n = self.b, self.t, self.h, self.d, self.u, self.n
        if self.flat is not None:
            return z.reshape(b * t, h * d).index_select(0, self.flat).view(-1, n, h, d)
        if u == t:
            return z
        return z[:, None].expand(b, t // u, t, h, d).reshape(-1, t, h, d)

    def apply(self, q, k, v, backend="npu"):
        b, t, h, d, u, n = self.b, self.t, self.h, self.d, self.u, self.n
        qc, qp = q.chunk(2, -1)
        kc, kp = k.chunk(2, -1)
        qp = self.rotate(qp) * self.left
        kp = self.rotate(kp)
        if self.scale is not None:
            qc = qc * self.scale
        qq = torch.cat((qc, qp), -1).reshape(-1, u, h * d)
        kk = self.select(torch.cat((kc, kp), -1))
        kc, kp = kk.chunk(2, -1)
        kk = torch.cat((kc, kp * self.right), -1).reshape(-1, n, h * d)
        vv = self.select(v).reshape(-1, n, h * d)
        if backend == "npu":
            import torch_npu

            y = torch_npu.npu_fusion_attention(
                qq,
                kk,
                vv,
                h,
                "BSH",
                atten_mask=self.mask,
                scale=d**-0.5,
                keep_prob=1.0,
                sparse_mode=1,
                inner_precise=1,
            )[0]
        else:
            a, r, z = [p.view(len(p), p.shape[1], h, d).transpose(1, 2) for p in (qq, kk, vv)]
            y = (
                (a @ r.transpose(-1, -2) * d**-0.5).masked_fill(self.mask, -torch.inf).softmax(-1) @ z
            ).transpose(1, 2)
        return y.reshape(b, t, h, d)


def reference(ids, kind, w, q, k, v):
    b, t, h, d = q.shape
    c, s, tau, _ = pos(t, h, d, t)

    def split(z):
        a, x, y = z.split((d // 2, d // 4, d // 4), -1)
        r = torch.cat((x * c[:, None] - y * s[:, None], x * s[:, None] + y * c[:, None]), -1)
        return a.transpose(1, 2), r.transpose(1, 2)

    a, x = split(q)
    r, y = split(k)
    vis = dense_reference(ids, t if kind == "F" else w, win_only=kind not in "LC")
    if kind in RETENTION:
        pin, keep = RETENTION[kind]
        for row, seq in enumerate(ids.tolist()):
            history = {}
            for i, token in enumerate(seq):
                for occ in history.values():
                    vis[row, i, occ[-keep:]] = True
                    if pin:
                        vis[row, i, occ[0]] = True
                history.setdefault(token, []).append(i)
    if kind == "C":
        lag = torch.arange(t)[:, None] - torch.arange(t)
        vis = (lag >= 0) & (lag < vis.sum(-1, keepdim=True))
    cnt = vis.view(b, t // 64, 64, t).any(2).sum(-1)
    scale = (cnt.float().log() / math.log(2048)).clamp_min(1).repeat_interleave(64, 1)
    diff = torch.arange(t)[:, None] - torch.arange(t)
    decay = torch.exp2(-diff.clamp_min(0)[None] / tau[:, None, None])
    scores = (a @ r.transpose(-1, -2) + (x @ y.transpose(-1, -2)) * decay) * scale[:, None, :, None] * d**-0.5
    prob = scores.masked_fill(~vis[:, None], -torch.inf).softmax(-1)
    return (prob @ v.transpose(1, 2)).transpose(1, 2)
