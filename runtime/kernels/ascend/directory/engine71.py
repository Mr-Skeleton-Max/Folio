"""32 MiB of addresses for both U4 modules. A single SSD access phase fetches keys and KV."""

import ctypes as C
from functools import lru_cache, partial
import mmap, os
from pathlib import Path
from time import perf_counter
from types import MethodType
from weakref import proxy, ref
import numpy as np
import torch
import scan69, engine70, resident
from fusion35 import launch
from group33 import check
from prefill67 import read
from rotate44 import Position
from stack import linear, norm


@lru_cache(None)
def ops():
    folder = Path(__file__).resolve().parent
    C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
    C.CDLL("libruntime.so", mode=C.RTLD_GLOBAL)
    so = C.CDLL(str(folder / "libledger71.so"))
    orig = resident.kernels()
    gather, publish = so.aclrtlaunch_gather71, so.aclrtlaunch_publish71
    for f in gather, publish:
        f.argtypes, f.restype = orig[0].argtypes, orig[0].restype
    io = C.CDLL(str(folder / "libio71.so"))
    P, I, L = C.c_void_p, C.c_int, C.c_int64
    io.load71.argtypes = [C.c_ulong, I, L, I] + [P] * 5
    io.finish71.argtypes = [L, I, P, P, I, P, P, P]
    io.append71.argtypes = [I, L, I, P, P, P]
    return orig[0], gather, publish, orig[-1], io


class Directory:
    def __init__(self, u):
        self.prepare, self.gather, self.publish, self.rank, self.io = ops()
        self.s = proxy(u.store)
        self.dev = u.dev
        self.table = torch.zeros(4194304 + 98304 * 8, device=u.dev, dtype=torch.float32)
        self.pending = torch.zeros(1024 * 72, device=u.dev, dtype=torch.float32)
        self.coeff = (
            torch.from_numpy(resident.regions._COEFF.copy())
            .view(torch.float32)
            .to(u.dev)
        )
        self.weight = torch.from_numpy(np.pad(self.s.weights69, (0, 3))).to(u.dev)
        self.t = 0
        self.request = None
        self.host = torch.empty((2048, 64), dtype=torch.float32, pin_memory=True)
        b = 1 if u.upper else 512
        self.ids = torch.empty((b, 64), dtype=torch.float32, pin_memory=True)
        self.keys = torch.empty((b, 4096), dtype=torch.float32, pin_memory=True)
        self.pages = np.empty(b * 64, np.int64)
        self.arena = np.frombuffer(mmap.mmap(-1, b * 64 * 5120), np.uint8)
        self.stage = C.addressof(C.c_char.from_buffer(u.store.buffer))
        self.read_batches = 0
        self.read_slots = 0

    def shortlist(self, x, slots):
        return slots

    def route(self, t, x, query):
        n = len(x)
        assert t == self.t and 0 < n <= 512 and x.shape == (n, 480) and t + n <= 2**24
        assert t % 1024 + n <= 1024
        launch(self.prepare, x, self.coeff, self.pending, n, t)
        if query:
            ids = x.new_empty((n, 64))
            launch(self.gather, self.pending, self.table, ids, n, t)
            ids = self.shortlist(x, ids)
            self.ids[:n].copy_(ids, non_blocking=True)
        # This bounded ring is only for appending and reading still uncommitted rows.
        off = t % 1024
        self.host[t % 2048 : t % 2048 + n].copy_(
            self.pending[8192:].view(1024, 64)[off : off + n], non_blocking=True
        )
        if query:
            packed = torch.cat((self.weight, x.flatten()))
            self.request = (t, n, torch.npu.current_stream().record_event(), packed)
        if t + n > 66:
            launch(self.publish, self.pending, self.table, self.table, n, t)
        self.t += n

    def append(self, ptr, n):
        s = self.s
        check(
            self.io.append71(s.fd[1], s.nkv, n, self.stage, ptr, self.host.data_ptr())
        )
        s.io["kv_write"] += n // 4
        s.nkv += n

    def append_one(self, row):
        s = self.s
        off = s.nkv % 4 * 1024
        s.pending[off : off + 1024] = row
        if off == 3072:
            s.nkv -= 3
            self.append(C.addressof(C.c_char.from_buffer(s.pending)), 4)
        else:
            s.nkv += 1

    def load(self, data):
        t, n, ready, _ = data
        ready.synchronize()
        s = self.s
        assert t == s.nkv
        count = self.io.load71(
            s.ctx,
            s.fd[1],
            t,
            n,
            self.ids.data_ptr(),
            self.host.data_ptr(),
            self.pages.ctypes.data,
            self.arena.ctypes.data,
            self.keys.data_ptr(),
        )
        check(count)
        self.read_batches += int(count > 0)
        self.read_slots += n
        s.io["kv_read"] += count
        return count

    def finish(self, data, count, current=None):
        t, n, _, packed = data
        rows = self.keys[:n].to(self.dev, non_blocking=True)
        y = rows.new_empty((n, 8))
        launch(self.rank, rows, packed, y, n, 64)
        chosen = y[:, :4].long()
        confidence = y[:, 4:].contiguous()
        selected = chosen.cpu().numpy()
        out = np.empty((n, 4, 4096), np.uint8)
        check(
            self.io.finish71(
                t,
                n,
                selected.ctypes.data,
                self.pages.ctypes.data,
                count,
                self.arena.ctypes.data,
                current.ctypes.data if current is not None else None,
                out.ctypes.data,
            )
        )
        cold = (
            torch.from_numpy(out).view(torch.bfloat16).view(1, n, 16, 512).to(self.dev)
        )
        return selected, chosen, confidence, cold


def features(u, ids, pos):
    h, _ = engine70.features(u, ids, pos)
    request = u.directory.request
    u.directory.request = None
    return h, request


def decode(u, request, active):
    d = u.directory
    count = d.load(request)
    torch.npu.set_device(u.dev)
    with torch.npu.stream(u.transfer_stream):
        selected, chosen, confidence, cold = d.finish(request, count)
        u.transfer_stream.synchronize()
    u.delivered = perf_counter()
    return (
        selected[0],
        confidence,
        (cold.view(1, 16, 512), chosen.view(1, 1, 4), confidence.view(1, 1, 4)),
    )


def append(u, unused, host):
    assert (
        host.flags.c_contiguous
        and host.shape == (len(host), 512)
        and host.dtype == np.int16
    )
    u.directory.append(host.ctypes.data, len(host))


def disk_engine(model, folder, directory=Directory):
    e = scan69.disk_engine(model, folder)
    try:
        for u in (e.a, e.b):
            u.upper = u is e.b
            u.directory = directory(u)
            u.features = MethodType(features, u)
            u.index = partial(decode, proxy(u))
            u.commit = MethodType(append, u)
            u.store.append = partial(directory.append_one, proxy(u.directory))
            assert not u.store.nkv
            os.ftruncate(u.store.fd[0], 0)
            del u.store.cursor, u.store.lanes, u.store.arena
        e.a.tile_read = MethodType(tile_read, e.a)
        e.close = partial(engine70.close_resident, ref(e))
        return e
    except Exception:
        e.close()
        raise


@torch.no_grad()
def tile_read(self, ids):
    n, t = len(ids), self.t
    assert t % 64 == n % 64 == 0 and 0 < n <= 512 - t % 512
    pos = Position(torch.arange(t, t + n), self.dev, self.tile)
    h, request = self.features(ids, pos)
    self.drain()
    job = self.pool.submit(self.directory.load, request)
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
    count = job.result()
    self._edge = self.pool.submit(self.commit, None, host)
    selected, chosen, confidence, cold = self.directory.finish(request, count, host)
    self.t += n
    y, remote = read(q, hot, cold, chosen, confidence, self.params, t)
    return self.model.combine(h, y, remote), selected
