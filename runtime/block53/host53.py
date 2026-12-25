from functools import lru_cache
from pathlib import Path
import ctypes as C
import numpy as np
import torch


@lru_cache(None)
def ops():
    lib = C.CDLL(str(Path(__file__).with_name("libtapeops.so")))
    lib.accumulate.argtypes = [C.c_void_p] * 3 + [C.c_int] * 4
    lib.accumulate.restype = C.c_int
    lib.remap_ids.argtypes = [C.c_void_p] * 4 + [C.c_int] * 3
    lib.remap_ids.restype = C.c_int
    return lib


def accumulate(d, sel, cpu):
    assert d.device.type == sel.device.type == cpu.device.type == "cpu"
    assert d.dtype == cpu.dtype and d.dtype in (torch.bfloat16, torch.float32)
    assert d.is_contiguous() and sel.is_contiguous() and cpu.is_contiguous()
    assert cpu.ndim == d.ndim == 2 and sel.ndim == 1 and sel.dtype == torch.int64
    assert len(sel) == len(cpu) and cpu.shape[1] == d.shape[1]
    result = ops().accumulate(
        d.data_ptr(),
        sel.data_ptr(),
        cpu.data_ptr(),
        len(d),
        len(sel),
        cpu.shape[1],
        d.element_size(),
    )
    if result:
        raise RuntimeError("invalid historical gradient address")


def compact(ids, offsets, start, size):
    assert (
        ids.flags.c_contiguous
        and offsets.flags.c_contiguous
        and offsets.dtype == ids.dtype == np.int32
    )
    assert len(offsets) >= start and ids.size < 2**31
    old = np.empty(min(start, ids.size), np.int64)
    local = np.empty_like(ids)
    count = ops().remap_ids(
        *(a.ctypes.data for a in (ids, offsets, old, local)), start, size, ids.size
    )
    return local, old[:count]


def lifetimes(raw):
    op = ops().lifetimes
    op.argtypes = [C.c_void_p] * 3 + [C.c_int]
    op.restype = C.c_int
    assert (
        raw.ndim == 1
        and raw.device.type == "cpu"
        and raw.dtype == torch.int64
        and len(raw) < 2**31
    )
    raw = raw.contiguous()
    prev = np.empty(len(raw), np.int64)
    ends = np.empty_like(prev)
    if op(raw.data_ptr(), prev.ctypes.data, ends.ctypes.data, len(raw)):
        raise ValueError("token outside the 32K vocabulary")
    return prev, ends


def pages(tape):
    compact = getattr(tape, "direct_codes", False)
    op = ops().pack_starts if compact else ops().pack_pages
    op.argtypes = [C.c_void_p] * 4 + [C.c_int] * 2
    op.restype = C.c_int
    z = np.ascontiguousarray(tape.routes[tape.block, tape.s], dtype=np.int64)
    assert (
        z.shape == (1, tape.n, 4)
        and tape.offsets.dtype == np.int32
        and tape.offsets.flags.c_contiguous
    )
    old = np.empty(64 + tape.n * 16, np.int64)
    out = (
        np.empty((1, tape.n, 4), np.int32)
        if compact
        else np.empty((1, tape.n, 16), np.int64)
    )
    n = op(*(a.ctypes.data for a in (z, tape.offsets, old, out)), tape.s, tape.n)
    if n < 0:
        raise ValueError("non-causal selected page")
    return out, old[:n]


def initial_layout(raw, prev, ends, width):
    """Produce the chronological and stable token-type permutations in pinned memory."""
    n = 32768
    assert raw.device.type == "cpu" and raw.dtype == torch.long and raw.shape == (n,)
    raw = raw.contiguous()
    for a in (prev, ends):
        assert a.dtype == np.int64 and a.flags.c_contiguous and a.shape == (n,)
    op = ops().initial_layout
    op.argtypes = [C.c_void_p] * 8 + [C.c_int]
    op.restype = C.c_int
    order = torch.empty(n, dtype=torch.long, pin_memory=True)
    undo = torch.empty_like(order, pin_memory=True)
    valid = torch.empty(n, dtype=torch.bool, pin_memory=True)
    pos = torch.empty((64, width), dtype=torch.int32, pin_memory=True)
    expiry = torch.empty_like(pos, dtype=torch.float32, pin_memory=True)
    if op(
        raw.data_ptr(),
        ends.ctypes.data,
        prev.ctypes.data,
        order.data_ptr(),
        undo.data_ptr(),
        valid.data_ptr(),
        pos.data_ptr(),
        expiry.data_ptr(),
        width,
    ):
        raise ValueError("invalid initial Ledger layout")
    return pos, order, undo, valid, expiry
