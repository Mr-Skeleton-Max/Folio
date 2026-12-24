"""Four differentiable dot products for each of the 64 addresses."""

import ctypes as C
from functools import lru_cache

import torch

from .reader import ROOT, metal


@lru_cache(None)
def cuda_match():
    op = C.CDLL(str(ROOT / "cuda/reader.so")).match
    op.argtypes = [C.c_void_p, C.c_int, C.c_int] + [C.c_void_p] * 6
    op.restype = C.c_int
    return op


def dispatch(bank, query, ids, values, *grad):
    tensors = bank, query, ids, values, *grad
    n = len(query)
    if bank.is_cuda:
        with torch.cuda.device(bank.device):
            ptrs = [t.data_ptr() for t in tensors]
            status = cuda_match()(
                torch.cuda.current_stream().cuda_stream,
                n,
                len(bank),
                *ptrs,
                *(() if grad else (None, None)),
            )
            if status:
                raise RuntimeError(f"CUDA matcher error {status}")
    else:
        kernel = metal().match_backward if grad else metal().match_forward
        kernel(
            *tensors, len(bank), threads=n * 256 * (1 if grad else 8), group_size=256
        )


class Match(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, query, ids):
        if (
            query.shape != (len(query), 240)
            or bank.shape != (len(bank), 240)
            or ids.shape != (len(query), 64)
            or not len(query)
            or bank.dtype != torch.float32
            or query.dtype != bank.dtype
            or ids.dtype != torch.int32
            or not all(
                x.device == query.device and x.is_contiguous()
                for x in (bank, query, ids)
            )
        ):
            raise ValueError(
                "expected contiguous FP32 records and 64 int32 indices per query"
            )
        out = query.new_empty(len(query), 64, 4)
        dispatch(bank, query, ids, out)
        ctx.save_for_backward(bank, query, ids)
        return out

    @staticmethod
    def backward(ctx, grad):
        bank, query, ids = ctx.saved_tensors
        db, dq = torch.zeros_like(bank), torch.empty_like(query)
        dispatch(bank, query, ids, grad.contiguous(), db, dq)
        return db, dq, None
