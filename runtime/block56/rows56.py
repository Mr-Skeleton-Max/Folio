import ctypes as C
import torch
from pathlib import Path
from functools import lru_cache


@lru_cache(None)
def kernel():
    k = C.CDLL(str(Path(__file__).with_name("librows56.so"))).rows56
    k.argtypes = [C.c_void_p] * 3 + [C.c_int] * 6
    k.restype = C.c_int
    return k


def rows(bank, ids, buf, workers, add=False):
    assert bank.device.type == buf.device.type == ids.device.type == "cpu"
    assert (
        bank.ndim == buf.ndim == 2
        and bank.shape[1] == buf.shape[1]
        and buf.dtype == bank.dtype
    )
    assert ids.dtype == torch.int64 and ids.ndim == 1 and len(ids) == len(buf)
    assert bank.is_contiguous() and buf.is_contiguous() and ids.is_contiguous()
    assert not add or bank.dtype in [torch.float32, torch.bfloat16]
    b = bank.element_size()
    if kernel()(
        bank.data_ptr(),
        ids.data_ptr(),
        buf.data_ptr(),
        len(ids),
        len(bank),
        bank.shape[1] * b,
        b,
        workers,
        add,
    ):
        raise ValueError("invalid historical address or layout")
