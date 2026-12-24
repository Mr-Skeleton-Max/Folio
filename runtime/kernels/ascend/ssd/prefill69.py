"""Folio dual-block inference with a single host transaction per prefill tile."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from group33 import RECORD, PAGE, check
from prefill66 import commit
from prefill67 import disk_engine as previous, read
from rotate44 import Position
from stack import linear, norm
import regions
from memory69 import StateView

ENTRY = np.dtype([("local", "<i8"), ("hist", "<i8"), ("record", RECORD)])
assert ENTRY.itemsize == 272 and PAGE == 4096


@lru_cache(None)
def op():
    fn = C.CDLL(str(Path(__file__).with_name("libindex69.so"))).index69
    fn.argtypes = (
        [C.c_ulong, C.c_int, C.c_int, C.c_int64, C.c_int]
        + [C.c_void_p, C.c_int] * 3
        + [C.c_void_p] * 12
    )
    fn.restype = C.c_int
    return fn


def prepare_store(s):
    if tuple(s.widths) != (81920,) * 3 or not s.dynamic:
        raise ValueError("Folio U4 requires three equal rotating index tables")
    s.weights69 = np.concatenate(
        [s.query.ravel(), s.sim.ravel(), s.bias.ravel(), [s.threshold]]
    ).astype(np.float32)
    assert s.weights69.shape == (301,) and regions._COEFF.dtype == np.int32
    assert s.cursor.size == 262144 and s.lanes.size == 81920
    assert s.cursor.dtype == s.lanes.dtype == np.uint8
    assert s.arena.flags.c_contiguous and s.arena.shape[1] == 4096


def index_tile(e, t, key, hist, ask=None):
    s = e.store
    n = len(key)
    pending = len(e.queue)
    assert (
        t == s.nkv
        and t % 64 == 0
        and s.nkeys == max(0, t - 66)
        and pending == min(t, 66)
    )
    assert (
        0 < n <= 512
        and n % 64 == 0
        and s.arena.shape[0] >= (5120 if ask is not None else 1024)
    )

    def matrix(x, width):
        if x is None:
            return (None, 0)
        assert x.dtype == np.float32 and x.shape == (n, width)
        assert (
            x.strides[1] == 4
            and 4 * width <= x.strides[0] <= 4096
            and x.strides[0] % 4 == 0
        )
        return x.ctypes.data, x.strides[0] // 4

    # Retain the same delayed-publication queue shared with the decode path.
    entries = np.empty(pending + n, ENTRY)
    if pending:
        addresses, k, h = zip(*(item[1:] for item in e.queue))
        old = entries[:pending]
        old["local"], old["hist"] = np.asarray(addresses)[:, [0, 3]].T
        r = old["record"]
        r["position"] = np.arange(t - pending + 1, t + 1)
        keys = np.asarray(k)
        r["key"] = keys[:, :96]
        r["history"] = h
        r["pad"][:, :48] = keys[:, 96:].view(np.uint8)
        r["pad"][:, 48:] = 0
    dirty = np.empty(2 * n, np.int64)
    slots = np.empty_like(dirty)
    counts = np.zeros(3, np.int64)
    if ask is not None:
        chosen = np.empty((n, 4), np.int64)
        conf = np.empty((n, 4), np.float32)
        out = np.zeros((n, 4, PAGE), np.uint8)
    else:
        chosen = conf = out = None
    # The device scorer encodes positions in FP32. Keep exact int64 beyond its range.
    device = getattr(e, "rerank", None) if ask is not None and t + n <= 2**24 else None
    arrays = (
        regions._COEFF,
        s.weights69,
        s.arena,
        s.cursor,
        s.lanes,
        entries,
        dirty,
        slots,
        counts,
        chosen if device is None else None,
        conf if device is None else None,
        out if device is None else device.records.numpy(),
    )
    check(
        op()(
            s.ctx,
            *s.fd,
            t,
            n,
            *matrix(key, 288),
            *matrix(hist, 96),
            *matrix(ask, 96),
            *(x.ctypes.data if x is not None else None for x in arrays),
        )
    )
    nr, nk, nd = map(int, counts)
    if device is not None:
        nk = device.query(s, t, key, ask, chosen, conf, out)
    s.io["index_read"] += nr
    s.io["kv_read"] += nk
    s.nkeys = max(t + n - 66, 0)
    tail = entries[-66:]
    a = np.column_stack((tail["local"],) * 3 + (tail["hist"],))
    r = tail["record"]
    k = np.column_stack((r["key"], r["pad"][:, :48].view(np.int8)))
    h = r["history"].copy()
    e.queue.clear()
    e.queue.extend(zip(range(s.nkeys, t + n), a, k, h))
    changes = dirty[:nd], s.arena, slots[:nd]
    if ask is None:
        return changes
    return chosen, conf, out, changes


def upper_commit(self, data, host):
    changes = index_tile(self, self.store.nkv, *data[:2])
    commit(self.store, changes, host)


def disk_engine(model, folder, *, native=True, state=True):
    e = previous(model, folder)
    try:
        if native:
            op()
            for u in e.a, e.b:
                prepare_store(u.store)
            e.a.tile_read = MethodType(tile_read, e.a)
            e.b.commit = MethodType(upper_commit, e.b)
        if state:
            for u in e.a, e.b:
                u.model = StateView(u)
        return e
    except Exception:
        e.close()
        raise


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
    hot = torch.cat((self.hot, row), 1)
    self.hot = row[:, -64:].clone()
    host = row.view(torch.int16).cpu().numpy()[0]
    selected, conf, out, changes = job.result()
    self._edge = self.pool.submit(commit, self.store, changes, host)
    # A page in this tile can only be read at least 62 tokens after it ends.
    ix = (selected + 1) // 4 - t // 4
    same = (selected >= 0) & (ix >= 0)
    out[same] = host.view(np.uint8).reshape(-1, PAGE)[ix[same]]
    self.t += n
    chosen = torch.from_numpy(selected).to(self.dev)
    confidence = torch.from_numpy(conf).to(self.dev)
    cold = torch.from_numpy(out).view(torch.bfloat16).view(1, n, 16, 512).to(self.dev)
    y, remote = read(q, hot, cold, chosen, confidence, self.params, t)
    return self.model.combine(h, y, remote), selected
