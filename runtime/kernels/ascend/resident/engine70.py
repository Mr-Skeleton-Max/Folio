"""Both U4 indices stay on device. The host receives completed selections and serves KV pages."""

import ctypes as C
from functools import lru_cache, partial
from weakref import proxy, ref
from pathlib import Path
from time import perf_counter
from types import MethodType
import os
import numpy as np
import torch
from torch.nn import functional as F
import scan69
from resident import Directory
from prefill66 import commit
from prefill67 import read
from group33 import check
from rotate44 import Position
from stack import linear, norm


@lru_cache(None)
def fetcher():
    f = C.CDLL(
        str(Path(__file__).resolve().parent.parent / "ssd/libindex69.so")
    ).fetch69
    f.argtypes = [C.c_ulong, C.c_int, C.c_int64, C.c_int] + [C.c_void_p] * 3
    f.restype = C.c_int
    return f


def features(self, ids, pos):
    """The original two feature paths with no host materialization of neural keys."""
    m = self.model
    n = len(ids)
    if n == 1:
        if not self.incremental:
            if self.trail is not None:
                self.shallow.set_trail(self.trail)
            self.incremental = True
        token = int(ids[0])
        lexical = self.phrase(token)
        if self.upper:
            val = linear(norm(self.bridge, m.unit), m.reduce)
            if self.hidden_recent is None:
                self.hidden_recent = val.new_zeros((1, 7, 32))
            buf = torch.cat((self.hidden_recent, val), 1)
            self.hidden_recent = buf[:, 1:]
            key = F.normalize(
                F.linear(lexical, self.weights).float().view(1, 3, 96), dim=-1
            )
            mixed = F.linear(buf.view(1, 1, 256), self.mixweights[288:])
            hist = F.normalize(mixed[:, :, :96].float(), dim=-1)
            base = self.bridge * 0.01 + mixed[:, :, 96:] * 0.04
        else:
            mixed = F.linear(lexical, self.mixweights)
            codes = F.normalize(mixed[:, :, :384].view(1, 4, 96).float(), dim=-1)
            key, hist = codes[:, :3], codes[:, 3:]
            base = self.emb.narrow(0, token, 1)[None] + mixed[:, :, 384:] * 0.04
        mem = self.recall(token, hist)
        z = base + linear(mem.bfloat16(), self.layers[0].read) * 0.25
        self.cache[1].layout = self.active.prepare(pos, ids)
        h = self.front.ledger(z + self.skip_res if self.upper else z, self.cache[1])
        pair = self.pooling(h, hist, mem)
        x = torch.cat((key.reshape(1, 288), pair[0]), 1)
    else:
        if self.incremental:
            self.trail = self.shallow.trail()
            self.incremental = False

        def phrase(x, recent):
            r = linear(norm(x, m.unit), m.reduce)
            buf = (
                F.pad(r, (0, 0, 7, 0)) if recent is None else torch.cat((recent, r), 1)
            )
            return buf.unfold(1, 8, 1).transpose(-1, -2).reshape(
                1, n, 256
            ).contiguous(), buf[:, -7:].clone()

        emb = m.net.embed(ids[None].to(self.dev)).bfloat16()
        lex, self.recent = phrase(emb, self.recent)
        key = F.normalize(
            F.linear(lex, self.weights).float().unflatten(-1, (3, 96)), dim=-1
        ).flatten(-2)
        if self.upper:
            p, self.hidden_recent = phrase(self.bridge, self.hidden_recent)
            base = self.bridge * 0.01
        else:
            p, base = lex, emb
        hist = F.normalize(
            linear(F.pad(p[:, :, :224], (0, 32)), m.write).float(), dim=-1
        )
        self.cache[1].layout = self.active.prepare(pos, ids)
        mem = m.streaming(ids, hist, self.matrix)
        z = (
            base
            + linear(p, m.mix) * 0.04
            + linear(mem.bfloat16(), self.layers[0].read) * 0.25
        )
        h = self.layers[1](z + self.skip_res if self.upper else z, self.cache[1])
        history, ask, self.trail = m.stream_align(h, hist, mem, self.trail)
        x = torch.cat((key, history, ask), -1)[0]
    y = self.directory.route(self.t, x, n == 1 or not self.upper)
    self.store.nkeys = max(self.t + n - 66, 0)
    if y is None:
        return h, None
    chosen = y[:, :4].long()
    confidence = y[:, 4:].contiguous()
    self.host_ids[:n].copy_(chosen, non_blocking=True)
    event = torch.npu.current_stream().record_event()
    return h, (event, chosen, confidence)


def decode_kv(self, data, decode):
    ready, chosen, confidence = data
    ready.synchronize()
    ids = self.host_ids[0].numpy().copy()
    cold = self.store.values(ids)
    self.host_buffer.copy_(torch.from_numpy(cold.view(np.int16)).view(1, 16, 512))
    with torch.npu.stream(self.transfer_stream):
        page = self.host_buffer.view(torch.bfloat16).to(self.dev, non_blocking=True)
        self.transfer_stream.synchronize()
    self.delivered = perf_counter()
    return ids, confidence, (page, chosen.view(1, 1, 4), confidence.view(1, 1, 4))


def read_pages(self, t, n, ready):
    out = np.zeros((n, 4, 4096), np.uint8)
    ready.synchronize()
    selected = self.host_ids[:n].numpy().copy()
    s = self.store
    count = fetcher()(
        s.ctx, s.fd[1], t, n, s.arena.ctypes.data, selected.ctypes.data, out.ctypes.data
    )
    check(count)
    s.io["kv_read"] += count
    return selected, out


def append(self, unused, host):
    commit(self.store, ((), None, ()), host)


@torch.no_grad()
def tile_read(self, ids):
    n, t = len(ids), self.t
    assert t % 64 == n % 64 == 0 and 0 < n <= 512 - t % 512
    pos = Position(torch.arange(t, t + n), self.dev, self.tile)
    h, (ready, chosen, confidence) = self.features(ids, pos)
    self.drain()
    job = self.pool.submit(read_pages, self, t, n, ready)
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
    selected, out = job.result()
    self._edge = self.pool.submit(self.commit, None, host)
    ix = (selected + 1) // 4 - t // 4
    same = (selected >= 0) & (ix >= 0)
    out[same] = host.view(np.uint8).reshape(-1, 4096)[ix[same]]
    self.t += n
    cold = torch.from_numpy(out).view(torch.bfloat16).view(1, n, 16, 512).to(self.dev)
    y, remote = read(q, hot, cold, chosen, confidence, self.params, t)
    return self.model.combine(h, y, remote), selected


def close_resident(handle):
    # serve.run keeps its previous local variable alive while constructing
    # the next stream. Drop the two 1 GiB tables at close, independently of GC.
    engine = handle()
    if engine is None:
        return
    del engine.close
    try:
        engine.close()
    finally:
        for u in engine.a, engine.b:
            u.__dict__.pop("directory", None)
            u.__dict__.pop("host_ids", None)


def disk_engine(model, folder):
    e = scan69.disk_engine(model, folder)
    try:
        fetcher()
        for u in (e.a, e.b):
            u.upper = u is e.b
            u.directory = Directory(u.store, u.dev)
            u.host_ids = torch.empty((512, 4), dtype=torch.long, pin_memory=True)
            u.features = MethodType(features, u)
            u.index = partial(decode_kv, proxy(u))
            u.commit = MethodType(append, u)
            # The shared constructor creates an exclusive new file. Keep only its
            # empty descriptor for compatibility with the original I/O accounting.
            assert u.store.nkeys == 0 and u.store.nkv == 0
            os.ftruncate(u.store.fd[0], 0)
            del u.store.cursor, u.store.lanes
        e.a.tile_read = MethodType(tile_read, e.a)
        e.close = partial(close_resident, ref(e))
        return e
    except Exception:
        e.close()
        raise
