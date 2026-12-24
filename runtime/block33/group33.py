"""Bounded AIO scratch space, one read/modify/write per unique bucket in each prefill tile."""

import ctypes as C
import mmap
import os
from pathlib import Path
import numpy as np
from store33 import PAGE, RECORD, Store


def check(code):
    if code < 0:
        raise OSError(-code, os.strerror(-code))


lib = C.CDLL(str(Path(__file__).with_name("libio33.so")))
lib.create_io.argtypes = [C.POINTER(C.c_ulong)]
lib.close_io.argtypes = [C.c_ulong]
lib.transfer_group.argtypes = [
    C.c_ulong,
    C.c_int,
    C.c_void_p,
    C.c_void_p,
    C.c_int,
    C.c_int,
]


class Grouped(Store):
    def __init__(self, path):
        super().__init__(path, True)
        self.buffer = mmap.mmap(-1, 256 * PAGE)
        self.ptr = C.addressof(C.c_char.from_buffer(self.buffer))
        self.ctx = C.c_ulong()
        check(lib.create_io(C.byref(self.ctx)))

    def close(self):
        check(lib.close_io(self.ctx))
        self.buffer.close()
        super().close()

    def transfer(self, file, pages, write=False):
        assert len(pages) <= 256
        offs = np.ascontiguousarray(pages, np.int64) * PAGE
        for i in range(0, len(offs), 64):
            check(
                lib.transfer_group(
                    self.ctx,
                    self.fd[file],
                    self.ptr + i * PAGE,
                    offs[i:].ctypes.data,
                    min(64, len(offs) - i),
                    int(write),
                )
            )
        self.io[("index", "kv")[file] + ("_write" if write else "_read")] += len(pages)

    def append_tile(self, words):
        assert (
            self.nkv % 4 == 0 and words.shape == (64, 512) and words.dtype == np.int16
        )
        self.buffer[: 16 * PAGE] = words.tobytes()
        self.transfer(1, np.arange(16) + self.nkv // 4, True)
        self.nkv += 64

    def put_many(self, items):
        assert len(items) <= 64
        groups = {}
        for j, addr, k, h in items:
            assert j == self.nkeys and j + 1 < self.nkv
            for i, a in enumerate(addr):
                groups.setdefault(self.bucket(i, a), []).append((j + 1, k, h))
            self.nkeys += 1
        order = sorted(groups, key=lambda z: not self.cursor[z])
        pages = np.asarray(order, np.int64)
        live = sum(bool(self.cursor[z]) for z in order)
        self.transfer(0, pages[:live])
        view = np.frombuffer(self.buffer, dtype=RECORD, count=16 * len(order)).reshape(
            -1, 16
        )
        if len(order) > live:
            self.buffer[live * PAGE : len(order) * PAGE] = bytes(
                (len(order) - live) * PAGE
            )
        for row, coord in enumerate(order):
            c = int(self.cursor[coord])
            for pos, k, h in groups[coord]:
                slot = c % 16
                view["position"][row, slot] = pos
                view["key"][row, slot] = k[:96]
                if k.size > 96:
                    view["pad"][row, slot, :k.size - 96] = k[96:].view(np.uint8)
                view["history"][row, slot] = h
                c = slot + 1
            self.cursor[coord] = c
        self.transfer(0, pages, True)

    def records(self, addresses):
        out = np.zeros((4, 16), dtype=RECORD)
        pages = [self.bucket(i, a) for i, a in enumerate(addresses)]
        live = [i for i, page in enumerate(pages) if self.cursor[page]]
        if live:
            self.transfer(0, [pages[i] for i in live])
            out[live] = np.frombuffer(
                self.buffer, dtype=RECORD, count=16 * len(live)
            ).reshape(-1, 16)
        return out

    def values(self, chosen):
        out = np.zeros((4, PAGE), np.uint8)
        live = chosen >= 0
        n = int(live.sum())
        if n:
            self.transfer(1, (chosen[live] + 1) // 4)
            out[live] = np.frombuffer(
                self.buffer, dtype=np.uint8, count=n * PAGE
            ).reshape(n, PAGE)
        return out
