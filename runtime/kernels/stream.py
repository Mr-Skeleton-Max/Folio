"""Incremental single-stream inference with external index and KV, for CUDA and Metal."""

import ctypes as C
import mmap
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np
import regions
import torch
from torch.nn import functional as F

from .model import block

PAGE = 4096
MAX_TILE = 512


@lru_cache(None)
def library(aio):
    lib = C.CDLL(
        str(Path(__file__).parent / "host" / ("direct.so" if aio else "index.so"))
    )
    if aio:
        lib.start_io.argtypes = [C.POINTER(C.c_ulong)]
        lib.finish_io.argtypes = [C.c_ulong]
    lib.index69.argtypes = (
        [C.c_ulong, C.c_int, C.c_int, C.c_int64, C.c_int]
        + [C.c_void_p, C.c_int] * 3
        + [C.c_void_p] * 12
    )
    lib.scatter_io.argtypes = [
        C.c_ulong,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_int,
        C.c_int,
    ]
    return lib


def check(rc):
    if rc < 0:
        raise OSError(-rc, os.strerror(-rc))


class Archive:
    """One independent pair of files and a 66-entry publication queue per block."""

    def __init__(self, stack, directory, model, direct):
        aio = direct and sys.platform == "linux"
        self.lib = library(aio)
        self.ctx = C.c_ulong()
        if aio:
            check(self.lib.start_io(C.byref(self.ctx)))
            stack.callback(self.lib.finish_io, self.ctx)
        self.files = []
        directory.mkdir()
        for name in ("index", "kv"):
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
            if direct and sys.platform == "linux":
                flags |= os.O_DIRECT
            fd = os.open(directory / name, flags, 0o600)
            stack.callback(os.close, fd)
            if direct and sys.platform == "darwin":
                import fcntl

                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            self.files.append(fd)
        os.ftruncate(self.files[0], 262144 * PAGE)
        self.cursor = np.zeros(262144, np.uint8)
        self.lanes = np.zeros(81920, np.uint8)
        self.queue = np.zeros((MAX_TILE + 66, 272), np.uint8)
        self.weights = (
            torch.cat(
                [
                    p.detach().float().flatten()
                    for p in (
                        model.query_gate,
                        model.sim_gate,
                        model.mix_bias,
                        model.threshold,
                    )
                ]
            )
            .cpu()
            .numpy()
        )
        if self.weights.shape != (301,):
            raise ValueError("expected U4 ranking parameters")
        self.memory = stack.enter_context(mmap.mmap(-1, 5120 * PAGE))
        self.base = C.addressof(C.c_char.from_buffer(self.memory))
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.pending = b""
        self.reads = np.zeros(2, np.int64)
        self.written = 0

    def submit(self, t, key, hist, ask, query):
        if len(query) not in (0, key.size(1)):
            raise ValueError("expected all queries or a write-only tile")
        # The worker owns a tile until complete(). SWA uses no archive data.
        arrays = [a[0].contiguous().cpu().numpy() for a in (key, hist, ask)]
        return self.pool.submit(self.lookup, t, *arrays, bool(len(query)))

    def lookup(self, t, key, hist, ask, read):
        n = len(key)
        if (
            not 0 < n <= MAX_TILE
            or key.shape != (n, 384)
            or hist.shape != ask.shape
            or hist.shape != (n, 96)
            or t != self.written
            or any(x.dtype != np.float32 for x in (key, hist, ask))
        ):
            raise ValueError("invalid U4 transaction")
        dirty, slots = np.empty((2, 2 * n), np.int64)
        counts = np.empty(3, np.int64)
        chosen = np.full((n, 4), -1, np.int64)
        conf = np.zeros((n, 4), np.float32)
        pages = np.zeros((n, 4, PAGE), np.uint8) if read else None
        arrays = (self.cursor, self.lanes, self.queue, dirty, slots, counts)
        check(
            self.lib.index69(
                self.ctx,
                *self.files,
                t,
                n,
                key.ctypes.data,
                384,
                hist.ctypes.data,
                96,
                ask.ctypes.data if read else None,
                96,
                regions._COEFF.ctypes.data,
                self.weights.ctypes.data,
                self.base,
                *(a.ctypes.data for a in arrays),
                chosen.ctypes.data,
                conf.ctypes.data,
                pages.ctypes.data if read else None,
            )
        )
        self.reads += counts[:2]
        check(
            self.lib.scatter_io(
                self.ctx,
                self.files[0],
                self.base,
                dirty.ctypes.data,
                slots.ctypes.data,
                int(counts[2]),
                1,
            )
        )
        pending = min(t, 66) + n
        self.queue[: min(pending, 66)] = self.queue[
            max(0, pending - 66) : pending
        ].copy()
        return chosen, conf, pages

    def complete(self, request, k, v):
        chosen, conf, pages = request.result()
        device = k.device
        raw = torch.stack((k, v), 1).bfloat16().contiguous().view(torch.int16).cpu()
        data = self.pending + raw.numpy().tobytes()
        first = self.written // 4
        count = len(data) // PAGE
        if pages is not None:
            # Supply selected pages inside this tile locally. finish() masks
            # every row that is too new, including a partially visible page.
            p = (chosen + 1) // 4
            here = (chosen >= 0) & (p >= first)
            if here.any():
                whole = np.frombuffer(data, dtype=np.uint8, count=count * PAGE).reshape(
                    -1, PAGE
                )
                pages[here] = whole[p[here] - first]
        if count:
            self.memory[: count * PAGE] = data[: count * PAGE]
            dest = np.arange(first, first + count, dtype=np.int64)
            check(
                self.lib.scatter_io(
                    self.ctx, self.files[1], self.base, dest.ctypes.data, None, count, 1
                )
            )
        self.pending = data[count * PAGE :]
        self.written += len(k)
        remote = (
            None
            if pages is None
            else torch.from_numpy(pages.view(np.int16)).view(torch.bfloat16).to(device)
        )
        return (
            torch.from_numpy(chosen)[None].to(device),
            torch.from_numpy(conf)[None].to(device),
            remote,
        )


class Stream:
    """Use as a context manager. All temporary files belong to this session."""

    @torch.no_grad()
    def __init__(self, model, folder, *, direct=False):
        if model.training or model.compute_dtype != torch.bfloat16:
            raise ValueError("streaming requires an evaluation model and BF16 KV")
        self.net = model
        self.vocab = model.projection()
        self.t = 0
        self.closed = False
        with ExitStack() as stack:
            path = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder)))
            self.states = [
                {"stream": Archive(stack, path / name, getattr(model, name), direct)}
                for name in ("lower", "upper")
            ]
            self.resources = stack.pop_all()

    def close(self):
        self.closed = True
        self.resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @torch.no_grad()
    def _tile(self, ids, decode):
        if self.closed:
            raise RuntimeError("closed Folio stream")
        if self.t + len(ids) > 2**24:
            raise ValueError("absolute FP32 position range exceeded")
        x = ids.to(self.vocab.device, dtype=torch.long)
        query = torch.arange(len(x), device=x.device)
        opts = (self.net.compute_dtype, self.net.native, self.t)
        try:
            bridge, self.lower_ids = block(
                self.net.lower, x, query, None, *opts, self.states[0]
            )
            out, self.upper_ids = block(
                self.net.upper,
                x,
                query if decode else query[:0],
                bridge,
                *opts,
                self.states[1],
            )
            self.t += len(ids)
            if decode:
                return F.linear(out[0], self.vocab).float()
        except BaseException:
            self.close()
            raise

    def prefill(self, ids, tile=MAX_TILE):
        if not 1 <= tile <= MAX_TILE:
            raise ValueError("tile must be in 1..512")
        ids = torch.as_tensor(ids).flatten()
        for i in range(0, len(ids), tile):
            self._tile(ids[i : i + tile], False)

    def step(self, token):
        return self._tile(torch.as_tensor(token).reshape(1), True)[0]
