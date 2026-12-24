"""Parallel affine prefixes sorted by token. One reduction tree for all run lengths."""

import ctypes as C
from functools import lru_cache

import torch
from torch.nn import functional as F

from .reader import ROOT, metal


@lru_cache(None)
def scan_op():
    op = C.CDLL(str(ROOT / "cuda/reader.so")).scan_tiles
    op.argtypes = [C.c_void_p] + [C.c_int] * 3 + [C.c_void_p] * 6
    op.restype = C.c_int
    return op


def prefix(token, a, b, inclusive=False):
    n, bands, _ = b.shape
    count = (n + 15) // 16

    def launch(mode, prev, factors, out):
        buf = token, a, b, prev, factors, out
        if b.is_cuda:
            with torch.cuda.device(b.device):
                rc = scan_op()(
                    torch.cuda.current_stream().cuda_stream,
                    n,
                    bands,
                    mode,
                    *(x.data_ptr() for x in buf),
                )
                if rc:
                    raise RuntimeError(f"CUDA segmented scan failed: {rc}")
        else:
            metal().scan_tiles(
                *buf, n, bands, mode, threads=count * bands * 96, group_size=96
            )

    if count > 1:
        factors = b.new_empty(count, bands)
        tails = b.new_empty(count, bands, 96)
        launch(0, b, factors, tails)
        # The last tile supplies no prefix to its right.
        prev = prefix(
            token[15::16][: count - 1].contiguous(), factors[:-1], tails[:-1], True
        )
    else:
        prev = b
    out = torch.empty_like(b)
    launch(1 if inclusive else 2, prev, out, out)
    return out


class Memory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tokens, x, rate):
        n = len(tokens)
        if (
            not n
            or tokens.shape != (n,)
            or tokens.dtype != torch.int32
            or x.shape != (n, 96)
            or rate.shape not in ((1, 4, 1), (n, 1, 1))
            or not all(
                t.is_contiguous() and t.device == x.device for t in (tokens, x, rate)
            )
            or x.dtype != torch.float32
            or rate.dtype != x.dtype
        ):
            raise ValueError(
                "expected contiguous sorted token IDs, FP32 writes and gates"
            )
        a = (1 - rate).expand(n, -1, -1).contiguous()
        before = prefix(tokens, a, rate * x[:, None])
        ctx.save_for_backward(tokens, x, rate, before, a)
        return before

    @staticmethod
    def backward(ctx, grad):
        tokens, x, rate, before, a = ctx.saved_tensors
        # Reverse the same exclusive scan. Each incoming adjoint covers
        # strictly later occurrences, including occurrences in later tiles.
        tail = prefix(tokens.flip(0), a.flip(0), grad.contiguous().flip(0)).flip(0)
        dx = (tail * rate).sum(1)
        dr = (
            (tail * (x[:, None] - before)).sum(-1, keepdim=True).sum_to_size(rate.shape)
        )
        return None, dx, dr


def state(layer, group, hist):
    token, order, undo = group
    token = token.int().contiguous()
    x = hist[0].index_select(0, order)
    stats = Memory.apply(token, x, layer.rate())
    trace = Memory.apply(token, x, layer.write(x, stats))
    return F.normalize(trace[:, 0].index_select(0, undo)[None], dim=-1, eps=1e-5)
