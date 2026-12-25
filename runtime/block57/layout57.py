"""Compile the causal layout once. Store compact CPU indices and exact rotation coefficients."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
from types import SimpleNamespace
import time, math
import numpy as np
import torch
import mask55, ooc53
from rotate44 import pack


@lru_cache(2)
def first_window(make, device):
    # A 32k initial window depends only on position. Never retain the tape
    # or its per-batch Ledger mask, and never cache subsequent windows here.
    from rotate44 import coefficients

    t = SimpleNamespace(
        n=32768,
        s=0,
        tau=torch.empty(0, device=device),
        common={"cs": coefficients(32768, device)},
    )
    return make(t, False)


def initial_plan(raw, prev, ends):
    from host53 import initial_layout

    n = 32768
    expiry = ends[:n]
    lost = np.minimum((expiry + 64) // 64, n // 64)
    counts = (
        np.arange(64, n + 1, 64)
        - np.bincount(lost, minlength=n // 64 + 1).cumsum()[:-1]
    )
    # counts includes the first 64 rows. The other 448 producers are
    # also present, even when some will expire within this group.
    width = (int(counts[::8].max()) + 448 + 63) // 64 * 64
    ix, order, undo, valid, last = initial_layout(raw[:n], prev[:n], expiry, width)
    empty = np.empty(0, np.int64)
    fields = (torch.empty(0), ix, torch.from_numpy(counts), order, undo, valid, last)
    return fields, empty, empty


def compile_tile(s, n, raw, prev, live, ends, pinned=False):
    with torch.no_grad():
        if pinned and s == 0 and n == 32768:
            return initial_plan(raw, prev, ends)
        j = np.arange(s, s + n)
        keys = np.concatenate((live, j))
        expiry = ends[keys]
        # Keys are ordered by absolute position. Exclude unseen future producers
        # before checking the expiry condition within each 512-query group.
        groups = [
            np.flatnonzero(expiry[: len(live) + i + 512] >= s + i)
            for i in range(0, n, 512)
        ]
        w = (max(map(len, groups)) + 63) // 64 * 64
        ix = np.full((len(groups), w), -1, np.int32)
        for i, group in enumerate(groups):
            ix[i, : len(group)] = group
        lost = (expiry + 64) // 64 - s // 64
        counts = (
            len(live)
            + np.arange(64, n + 1, 64)
            - np.bincount(lost.clip(0, n // 64), minlength=n // 64 + 1).cumsum()[:-1]
        )
        order = np.argsort(raw[s : s + n].numpy(), kind="stable")
        undo = np.empty_like(order)
        undo[order] = np.arange(n)
        prior = prev[s : s + n][order]
        take = np.flatnonzero((prior >= 0) & (prior < s))
        valid = prior >= s
        fields = (
            pack(torch.from_numpy(j)),
            torch.from_numpy(ix),
            torch.from_numpy(counts),
            torch.from_numpy(order),
            torch.from_numpy(undo),
            torch.from_numpy(valid),
        )
        if pinned:
            fields = tuple(v.pin_memory() for v in fields)
        return fields, take, prior[take]


def build(t):
    dev = t.tau.device
    n, s = t.n, t.s
    plan = t.common.pop("compiled")
    prev = t.live[s]
    ix = plan[1].to(dev, non_blocking=True)
    width = ix.shape[1]
    if len(plan) == 7:
        old = ix
        flat = ix.flatten()
        last = plan[6].to(dev, non_blocking=True)
        at = torch.arange(n, device=dev, dtype=torch.int32)
    else:
        keys = np.concatenate((prev, np.arange(s, s + n)))
        expires = t.ends[keys]
        if getattr(t, "matrix_replay", False) == "direct":
            # Positions and expiries are exact in FP32 for the supported
            # stream lengths (up to 2**24 tokens). Gather each pair once.
            flat = ix.clamp_min(0).flatten()
            pair = t.upload(
                torch.from_numpy(np.stack((keys, expires), 1).astype(np.float32))
            )
            packed = pair.index_select(0, flat).view(-1, width, 2)
            old, last = packed.permute(2, 0, 1).contiguous().unbind()
            at = pair[-n:, 0]
        else:
            flat = ix.clamp_min(0).long().flatten()
            pos = t.upload(torch.from_numpy(keys))
            old = pos.index_select(0, flat).view(-1, width)
            last = (
                t.upload(torch.from_numpy(expires))
                .index_select(0, flat)
                .view(-1, width)
            )
            at = pos[-n:]
        last = last.masked_fill(ix < 0, -1)
    queries = at.view(-1, 512, 1).float()
    if getattr(t, "matrix_replay", False) == "direct":
        from kernels.ascend.train.native import launch

        assert n == 32768 and width % 64 == 0 and old.shape == (64, width)
        mask = torch.empty((64, 1, 512, width), dtype=torch.bool, device=dev)
        launch("stream_mask", (old.float(), last.float(), mask), width, s)
    else:
        mask = ((old.float()[:, None] > queries) | (last.float()[:, None] < queries))[
            :, None
        ]
    right = torch.exp2(
        (old - at[511::512, None]).clamp_max(0).float()[..., None] / t.tau
    ).bfloat16()[..., None]
    scale = (
        (t.upload(plan[2].float()).log() / math.log(2048))
        .clamp_min(1)
        .repeat_interleave(64)[:, None]
    )
    if not hasattr(t, "layout_left"):
        tau = 64.0 * 8.0 ** (torch.arange(4) / 3.0)
        t.layout_left = torch.exp2(
            (511 - torch.arange(n).remainder(512))[:, None] / tau
        ).to(dev)
    bands = []
    if len(plan) == 7 and t.length == n:
        # Each 512-row group's union includes its 448 later producers.
        # Crop only trailing invalid columns, before both K/V expansion and FA.
        sizes = plan[2].numpy()[::8] + 448
        for start in range(0, 64, 16):
            end = start + 16
            w = (int(sizes[start:end].max()) + 63) // 64 * 64
            bands.append(
                (
                    ix[start:end, :w].contiguous(),
                    right[start:end, :w].contiguous(),
                    mask[start:end, :, :, :w].contiguous(),
                )
            )
    return SimpleNamespace(
        prev=prev,
        width=width,
        bands=bands,
        flat=flat,
        mask=mask,
        right=right,
        scale=scale.bfloat16()[None, :, :, None],
        left=(t.layout_left * scale).bfloat16()[None, :, :, None],
        cs=t.common["cs"],
    )


@contextmanager
def compiled(enabled):
    if not enabled:
        yield
        return
    orig = ooc53.begin
    old = mask55.LazyGeometry
    pending = {}
    with ThreadPoolExecutor(max_workers=1) as pool:

        def begin(t, s, reverse):
            matrix = getattr(t, "matrix_replay", False)
            cut = getattr(t, "cut", 0)
            if not matrix and not hasattr(t, "cut"):
                return orig(t, s, reverse)
            if not hasattr(t, "plans"):
                t.plans = {}
                t.plan_bytes = 0
                t.plan_wait = 0.0
            if not reverse and s + t.n < (t.length if matrix else cut):
                start = s + t.n
                pending[start] = pool.submit(
                    compile_tile,
                    start,
                    t.n,
                    t.raw,
                    t.prev,
                    t.live[start],
                    t.ends,
                    matrix == "direct",
                )
            if s >= cut and not matrix:
                return orig(t, s, reverse)
            t.begin(s, reverse)
            if not reverse:
                stamp = time.perf_counter()
                plan = (
                    pending.pop(s).result()
                    if s in pending
                    else compile_tile(
                        s, t.n, t.raw, t.prev, t.live[s], t.ends, matrix == "direct"
                    )
                )
                t.plan_wait += time.perf_counter() - stamp
                if s < cut:
                    t.plans[s] = plan
                t.plan_bytes += (
                    sum(x.nbytes for x in plan[0]) + plan[1].nbytes + plan[2].nbytes
                )
            else:
                plan = t.plans.pop(s)
            fields, take, ids = plan
            if len(fields) == 7:
                from rotate44 import coefficients

                t.common["cs"] = coefficients(t.n, t.tau.device)
            else:
                t.common["cs"] = fields[0].to(t.tau.device, non_blocking=True)
            t.common["compiled"] = fields
            order, undo, valid = (
                v.to(t.tau.device, non_blocking=True) for v in fields[3:6]
            )
            t.common["order"] = (order, undo, valid[:, None, None], take, ids)

        def geometry(t, ledger):
            if t.s >= getattr(t, "cut", 0) and not getattr(t, "matrix_replay", False):
                return old(t, ledger)
            if ledger:
                return build(t)
            if t.s == 0:
                if getattr(t, "matrix_replay", False) == "direct" and t.n == 32768:
                    return first_window(old, t.tau.device)
                return old(t, False)
            if not hasattr(t, "window"):
                t.window = old(t, False)
            window = copy(t.window)
            window.cs = t.common["cs"]
            window.prev = np.arange(t.s - 64, t.s)
            return window

        try:
            ooc53.begin = begin
            mask55.LazyGeometry = geometry
            yield
        finally:
            ooc53.begin = orig
            mask55.LazyGeometry = old
