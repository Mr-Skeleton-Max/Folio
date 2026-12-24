"""Folio 910B3 prefill. Keep the original SSD transaction and decode engines."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from prefill66 import PAGE, commit, index_tile
from prefill66 import disk_engine as baseline
from rotate44 import Position
from stack import linear, norm


@lru_cache(None)
def kernel():
    C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
    C.CDLL("libruntime.so", mode=C.RTLD_GLOBAL)
    root = Path(__file__).parent
    op = C.CDLL(str(root / "libledger67.so")).aclrtlaunch_prefill67
    enqueue = C.CDLL(str(root / "libqueue67.so")).enqueue67
    enqueue.argtypes = [C.c_void_p] * 9 + [C.c_uint32] * 2
    enqueue.restype = C.c_int
    return enqueue, op


def read(q, hot, cold, ids, conf, params, start):
    n = q.shape[1]
    assert 0 < n <= 512 and n % 64 == 0 and 0 <= start <= 2**32 - n
    assert (
        q.shape == (1, n, 4, 64)
        and hot.shape == (1, n + 64, 512)
        and cold.shape == (1, n, 16, 512)
    )
    assert ids.shape == conf.shape == (n, 4) and params.numel() == 20
    assert q.dtype == hot.dtype == cold.dtype == torch.bfloat16
    assert ids.dtype == torch.long and conf.dtype == params.dtype == torch.float32
    assert q.device.type == "npu"
    inputs = (q, hot, cold, ids, conf, params)
    assert all(z.is_contiguous() and z.device == q.device for z in inputs)
    y = torch.empty_like(q)
    remote = conf.new_empty((1, n, 64))
    enqueue, op = kernel()
    rc = enqueue(op, *(z.data_ptr() for z in (*inputs, y, remote)), n, start)
    if rc:
        raise RuntimeError(f"Folio prefill dispatch failed ({rc})")
    return y, remote


def disk_engine(model, folder):
    kernel()
    engine = baseline(model, folder)
    engine.a.tile_read = MethodType(tile_read, engine.a)
    return engine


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
