"""Coalesce direct reads without exposing later writes to earlier queries."""

import numpy as np
import ctypes as C
from functools import lru_cache
from pathlib import Path
from group33 import PAGE, RECORD
from disk42 import address, compact, softmax
import regions as reg


def fetch(s, file, indices, out):
    for i in range(0, len(indices), 256):
        ids = indices[i : i + 256]
        s.transfer(file, ids)
        out[i : i + len(ids)] = np.frombuffer(
            s.buffer, np.uint8, count=len(ids) * PAGE
        ).reshape(-1, PAGE)


@lru_cache(None)
def gather():
    op = C.CDLL(str(Path(__file__).with_name("librank53.so"))).gather_scores
    op.argtypes = [C.c_void_p] * 6 + [C.c_int]
    op.restype = None
    return op


def rank(s, rows, key, ask):
    assert rows.dtype == RECORD and rows.flags.c_contiguous and rows.shape == (64, 64)
    k = np.ascontiguousarray(compact(key, True), np.int8)
    aq = np.ascontiguousarray(reg.quant(ask), np.int8)
    assert k.shape == (64, 144) and aq.shape == (64, 96)
    ids = np.full((64, 64), -1, np.int64)
    sims = np.zeros((64, 64, 3), np.float32)
    hist = np.zeros((64, 64), np.float32)
    gather()(*(z.ctypes.data for z in (rows, k, aq, ids, sims, hist)), len(rows))
    a = aq.astype(np.float32) / 256
    prior = (s.query @ a[..., None]).squeeze(-1) + s.bias
    loc = (sims * softmax(prior[:, None] + sims @ s.sim.T)).sum(-1)
    scores = 4 * loc + hist
    scores[ids < 0] = -1e4
    pick = reg.choose(ids, scores)
    valid = pick >= 0

    def selected(x):
        return np.take_along_axis(x, pick, -1)

    chosen = np.where(valid, selected(ids), -1)
    logits = 48 * loc + np.logaddexp(0, 18 * (hist - s.threshold))
    logits[ids < 0] = -1e4
    shifted = logits - logits.max(-1, keepdims=True)
    conf = (
        selected(shifted)
        - np.log(np.exp(shifted).sum(-1, keepdims=True))
        + 24 * (selected(loc) - 1)
    )
    return chosen, np.where(valid, conf, 0).astype(np.float32)


def batch(e, t, keys, hist, ask, host):
    s = e.store
    assert s.nkv == t and t % 64 == 0 and s.nkeys == max(0, t - 66) and s.dynamic
    addr, loc, state = s.prepare_keys(keys, hist)
    reads = address(keys, ask, s.widths) + np.asarray(s.offsets[:4])
    # The delayed queue is longer than a tile. Every write references a
    # previous tile. Only its *schedule* may be computed ahead of the queries.
    writes = []
    for j in range(64):
        if len(e.queue) == 66:
            pos, h, k, v = e.queue.popleft()
            assert pos == t + j - 66 == s.nkeys and pos + 1 < t
            lane = int(s.lanes[h[0]])
            s.lanes[h[0]] = (lane + 1) % 3
            writes.append(
                (j, (s.bucket(lane, h[lane]), s.bucket(3, h[3])), pos + 1, k, v)
            )
            s.nkeys += 1
        e.queue.append((t + j, addr[j].copy(), loc[j].copy(), state[j].copy()))
    dirty = np.unique(np.asarray([w[1] for w in writes], np.int64))
    pages = np.union1d(reads, dirty)
    live = pages[s.cursor[pages] > 0]
    data = np.zeros((len(pages), PAGE), np.uint8)
    old = np.empty((len(live), PAGE), np.uint8)
    fetch(s, 0, live, old)
    data[np.searchsorted(pages, live)] = old
    view = data.view(RECORD)
    rows = np.empty((64, 4, 16), RECORD)
    readix = np.searchsorted(pages, reads)
    offsets = {page: i for i, page in enumerate(pages)}
    it = iter(writes)
    scheduled = next(it, None)
    for j in range(64):
        if scheduled is not None and scheduled[0] == j:
            _, pair, pos, k, v = scheduled
            for p in pair:
                slot = int(s.cursor[p]) % 16
                record = view[offsets[p], slot]
                record["position"] = pos
                record["key"] = k[:96]
                record["pad"][:48] = k[96:].view(np.uint8)
                record["history"] = v
                s.cursor[p] = slot + 1
            scheduled = next(it, None)
        # Snapshot only the four pages in this request before the next eviction.
        rows[j].view(np.uint8)[:] = data[readix[j]]
    if len(dirty):
        s.buffer[: len(dirty) * PAGE] = data[np.searchsorted(pages, dirty)].tobytes()
        s.transfer(0, dirty, True)
    chosen, conf = rank(s, rows.reshape(64, 64), keys, ask)
    assert ((chosen < 0) | (chosen <= t + np.arange(64)[:, None] - 66)).all()
    valid = chosen >= 0
    pages, ix = np.unique((chosen[valid] + 1) // 4, return_inverse=True)
    assert (pages < t // 4).all()
    kv = np.empty((len(pages), PAGE), np.uint8)
    fetch(s, 1, pages, kv)
    out = np.zeros((64, 4, PAGE), np.uint8)
    out[valid] = kv[ix]
    s.append_tile(host)
    return chosen, conf, out.view(np.int16).reshape(64, 16, 512)


def tiled(e, t, keys, hist, ask, host):
    chunks = []
    for i in range(0, len(keys), 64):
        u = slice(i, i + 64)
        if hasattr(host, "result"):
            host = host.result()
        chunks.append(batch(e, t + i, keys[u], hist[u], ask[u], host[u]))
    return tuple(np.concatenate(xs) for xs in zip(*chunks))
