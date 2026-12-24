"""Causal tile transactions for Folio's two O_DIRECT stores."""

import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
from types import MethodType

import numpy as np
import torch

from disk42 import address
from group33 import RECORD, PAGE
from pages53 import rank
from direct66 import setup, copy_pages
from rotate44 import Position
from stack import linear, norm
from stream53 import Stream53
from mask66 import TileMask
from attend66 import attend


@lru_cache(None)
def snapshot():
    f = C.CDLL(str(Path(__file__).with_name("snapshot.so"))).snapshot
    f.argtypes = [C.c_void_p] * 6 + [C.c_int] * 2
    f.restype = None
    return f


def schedule(e, t, keys, hist):
    s = e.store
    n = len(keys)
    assert t == s.nkv and s.nkeys == max(0, t - 66) and len(e.queue) == min(t, 66)
    a, k, h = s.prepare_keys(keys, hist)
    # Only the final 66 anchors survive outside this transaction.
    pending = len(e.queue)
    m = max(0, pending + n - 66)
    if pending:
        a0, k0, h0 = zip(*(item[1:] for item in e.queue))
        a, k, h = (
            np.concatenate((old, new)) for old, new in ((a0, a), (k0, k), (h0, h))
        )
    e.queue.clear()
    e.queue.extend(
        (t - pending + i, a[i].copy(), k[i].copy(), h[i].copy())
        for i in range(m, len(a))
    )
    records = np.zeros(m, RECORD)
    records["position"] = np.arange(s.nkeys + 1, s.nkeys + m + 1)
    records["key"] = k[:m, :96]
    records["pad"][:, :48] = k[:m, 96:].view(np.uint8)
    records["history"] = h[:m]
    s.nkeys += m
    # Per-address occurrence rank in chronological order, even on collisions.
    a = a[:m]
    unique, inv, counts = np.unique(a[:, 0], return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    lane = np.empty(m, np.int64)
    lane[order] = np.arange(m) - np.repeat(counts.cumsum() - counts, counts)
    lane = (lane + s.lanes[a[:, 0]]) % 3
    s.lanes[unique] = (s.lanes[unique] + counts) % 3
    write = np.column_stack(
        (np.asarray(s.offsets)[lane] + a[np.arange(m), lane], s.offsets[3] + a[:, 3])
    )
    return write, records


def index_tile(e, t, keys, hist, ask=None):
    s = e.store
    n = len(keys)
    write, records = schedule(e, t, keys, hist)
    dirty = np.unique(write)
    if ask is not None:
        reads = address(keys, ask, s.widths) + np.asarray(s.offsets[:4])
        pages = np.union1d(reads, dirty)
        read_ix = np.searchsorted(pages, reads)
        rows = np.empty((n, 64), RECORD)
    else:
        pages = dirty
    data = s.arena[: len(pages)]
    cursor = s.cursor[pages]
    live = np.flatnonzero(cursor)
    data[cursor == 0] = 0
    copy_pages(s, 0, data, pages[live], live)
    w = np.searchsorted(pages, write)
    snapshot()(
        data.ctypes.data,
        cursor.ctypes.data,
        w.ctypes.data,
        records.ctypes.data,
        read_ix.ctypes.data if ask is not None else None,
        rows.ctypes.data if ask is not None else None,
        n,
        n - len(records),
    )
    s.cursor[pages] = cursor
    changes = dirty, data, np.searchsorted(pages, dirty)
    if ask is None:
        return changes
    choices = [
        rank(s, rows[i : i + 64], keys[i : i + 64], ask[i : i + 64])
        for i in range(0, n, 64)
    ]
    chosen, conf = (np.concatenate(v) for v in zip(*choices))
    assert ((chosen < 0) | (chosen <= t + np.arange(n)[:, None] - 66)).all()
    ids = (chosen + 1) // 4
    disk = (chosen >= 0) & (ids < t // 4)
    pages, inv = np.unique(ids[disk], return_inverse=True)
    kv = s.arena[3072 : 3072 + len(pages)]
    copy_pages(s, 1, kv, pages)
    out = np.zeros((n, 4, PAGE), np.uint8)
    out[disk] = kv[inv.ravel()]
    return chosen, conf, out, changes


def commit(s, changes, host):
    dirty, data, ix = changes
    buf = np.frombuffer(s.buffer, np.uint8).reshape(-1, PAGE)
    copy_pages(s, 0, data, dirty, ix, True)
    # One aligned sequential append instead of one AIO request per 4 tokens.
    assert s.nkv % 64 == 0 and host.shape == (len(host), 512) and host.dtype == np.int16
    buf[: len(host) // 4] = host.view(np.uint8).reshape(-1, PAGE)
    if (
        os.pwrite(s.fd[1], memoryview(s.buffer)[: host.nbytes], s.nkv * 1024)
        != host.nbytes
    ):
        raise IOError("short direct KV append")
    s.io["kv_write"] += len(host) // 4
    s.nkv += len(host)


def upper_commit(self, data, host):
    changes = index_tile(self, self.store.nkv, *data[:2])
    commit(self.store, changes, host)


@torch.no_grad()
def tile_read(self, ids):
    n, t = len(ids), self.t
    assert t % 64 == n % 64 == 0 and 0 < n <= 512 - t % 512
    pos = Position(torch.arange(t, t + n), self.dev, self.tile)
    h, data = self.features(ids, pos)
    self.drain()
    job = self.pool.submit(index_tile, self, t, *data)
    layout = self.local_layout(pos)
    for i in range(2, 5):
        self.cache[i].layout = layout
        h = self.layers[i](h, self.cache[i])
    layer = self.layers[-1]
    q, k, v = linear(norm(h, layer.attn), layer.qkv).view(1, n, 3, 4, 64).unbind(2)
    q = pos.rotate(norm(q, layer.q))
    k = pos.rotate(norm(k, layer.k)).flatten(2)
    row = torch.cat(
        (
            k,
            self.values.index_select(0, ids.to(self.dev))[None],
            v.flatten(2)[:, :, 64:],
        ),
        -1,
    )
    if self.hot is None:
        self.hot = torch.zeros_like(row[:, :64])
    hot = torch.cat((self.hot, row), 1).unfold(1, 65, 1).transpose(-1, -2)
    self.hot = row[:, -64:].clone()
    host = row.view(torch.int16).cpu().numpy()[0]
    selected, conf, out, changes = job.result()
    self._edge = self.pool.submit(commit, self.store, changes, host)
    # A page in this tile can only be read at least 62 tokens after it ends.
    ix = (selected + 1) // 4 - t // 4
    same = (selected >= 0) & (ix >= 0)
    out[same] = host.view(np.uint8).reshape(-1, PAGE)[ix[same]]
    self.t += n
    chosen = torch.from_numpy(selected).to(self.dev)[None]
    confidence = torch.from_numpy(conf).to(self.dev)[None]
    position = pos.pos.to(self.dev)
    cold = torch.from_numpy(out).view(torch.bfloat16).view(1, n, 16, 512).to(self.dev)
    return attend(
        self.model, h, q, position, chosen, confidence, hot, cold, self.tau
    ), selected


class Stream66(Stream53):
    def close(self):
        try:
            super().close()
        finally:
            # Drop bound methods installed by token53 and this module. Otherwise
            # their cycles retain both engines' NPU workspaces until cyclic GC.
            for stream in self.a, self.b:
                stream.store.__dict__.pop("arena", None)
                for name in (
                    "original_features",
                    "features",
                    "phrase",
                    "tile_read",
                    "commit",
                ):
                    stream.__dict__.pop(name, None)


def disk_engine(model, folder):
    if model.drop_lower or model.drop_upper:
        raise ValueError("requires both Folio readers")
    snapshot()
    e = Stream66(model, folder).optimize("tail")
    try:
        setup(e.a.store, True)
        setup(e.b.store, False)
        e.a.active = TileMask(e.a.dev)
    except Exception:
        e.close()
        raise
    e.a.tile_read = MethodType(tile_read, e.a)
    e.b.commit = MethodType(upper_commit, e.b)
    return e
