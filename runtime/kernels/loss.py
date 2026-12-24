"""Full 32k vocabulary, one dense next-token target for each query."""

import ctypes as C
from functools import lru_cache

import torch
from torch.nn import functional as F

from .reader import ROOT, metal


@lru_cache(None)
def op():
    fn = C.CDLL(str(ROOT / "cuda/reader.so")).cross_entropy
    fn.argtypes = [C.c_void_p, C.c_int] + [C.c_void_p] * 4
    fn.restype = C.c_int
    return fn


class DenseLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target):
        n = len(logits)
        if (
            not 0 < n <= 65536
            or logits.shape != (n, 32000)
            or target.shape != (n,)
            or target.dtype != torch.long
            or target.device != logits.device
            or logits.dtype != torch.bfloat16
        ):
            raise ValueError(
                "expected BF16 logits [n,32000] and one int64 target per row"
            )
        losses = logits.new_empty(n, dtype=torch.float32)
        grad = torch.empty_like(logits, memory_format=torch.contiguous_format)
        tensors = logits.contiguous(), target.contiguous(), losses, grad
        if logits.is_cuda:
            with torch.cuda.device(logits.device):
                rc = op()(
                    torch.cuda.current_stream().cuda_stream,
                    n,
                    *(p.data_ptr() for p in tensors),
                )
            if rc:
                raise RuntimeError(f"CUDA cross entropy failed: {rc}")
        else:
            metal().cross_entropy(*tensors, n, threads=n * 1024, group_size=1024)
        ctx.save_for_backward(grad)
        return losses.mean()

    @staticmethod
    def backward(ctx, scale):
        return ctx.saved_tensors[0] * scale, None


def criterion(logits, target):
    if (
        logits.dtype == torch.bfloat16
        and logits.device.type in ("cuda", "mps")
        and len(logits) <= 65536
    ):
        return DenseLoss.apply(logits, target)
    return F.cross_entropy(logits.float(), target)
