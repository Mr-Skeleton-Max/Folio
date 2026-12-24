"""DMA directly into a fixed host page arena, including non-contiguous slots."""

from pathlib import Path
import ctypes as C
import mmap
import numpy as np
from group33 import PAGE, check, lib


def setup(s, lower):
    f = C.CDLL(str(Path(__file__).with_name("snapshot.so")))
    f.start_io.argtypes = [C.POINTER(C.c_ulong)]
    s.scatter = f.scatter_io
    s.scatter.argtypes = [
        C.c_ulong,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_int,
        C.c_int,
    ]
    s.scatter.restype = C.c_int
    # The first four index addresses and two writes may all be different.
    # The upper block only publishes. No history survives in this scratch.
    s.arena = np.frombuffer(
        mmap.mmap(-1, (10 if lower else 2) * 512 * PAGE), np.uint8
    ).reshape(-1, PAGE)
    ctx = C.c_ulong()
    check(f.start_io(C.byref(ctx)))
    check(lib.close_io(s.ctx))
    s.ctx = ctx


def copy_pages(s, file, buf, pages, slots=None, write=False):
    if not len(pages):
        return
    assert pages.flags.c_contiguous and pages.dtype == np.int64 and pages.ndim == 1
    assert buf.flags.c_contiguous and buf.ctypes.data % PAGE == 0
    if slots is not None:
        assert (
            slots.shape == pages.shape
            and slots.dtype == np.int64
            and slots.flags.c_contiguous
        )
        assert slots.min() >= 0 and slots.max() < len(buf)
    else:
        assert len(pages) <= len(buf)
    check(
        s.scatter(
            s.ctx,
            s.fd[file],
            buf.ctypes.data,
            pages.ctypes.data,
            None if slots is None else slots.ctypes.data,
            len(pages),
            int(write),
        )
    )
    s.io[("index", "kv")[file] + ("_write" if write else "_read")] += len(pages)
