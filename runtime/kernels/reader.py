"""Split-horizon sparse attention. The reference and native paths share the same page map."""

import ctypes as C
from functools import lru_cache
from pathlib import Path

import torch

ROOT = Path(__file__).parent


@lru_cache(None)
def cuda():
    op = C.CDLL(str(ROOT / "cuda/reader.so")).folio
    op.argtypes = [C.c_void_p] + [C.c_int] * 3 + [C.c_void_p] * 14
    op.restype = C.c_int
    return op


@lru_cache(None)
def metal():
    return torch.mps.compile_shader(
        "\n".join(
            (ROOT / "mps" / name).read_text()
            for name in ("reader.metal", "matching.metal", "loss.metal", "scan.metal")
        )
    )


def launch(args, outputs, grad=()):
    q, k, _, idx, _, _ = args
    n, width = idx.shape
    if q.is_cuda:
        with torch.cuda.device(q.device):
            buffers = [t.data_ptr() for t in (*args, *outputs, *grad)]
            status = cuda()(
                torch.cuda.current_stream().cuda_stream,
                n,
                len(k),
                width,
                *buffers,
                *([None] * (14 - len(buffers))),
            )
            if status:
                raise RuntimeError(f"Folio CUDA launch error {status}")
    else:
        kernel = metal().backward_read if grad else metal().forward_read
        kernel(
            *args,
            *(grad or outputs),
            len(k),
            width,
            threads=n * 4 * 128,
            group_size=128,
        )


class Native(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        q = args[0]
        out = torch.empty_like(q), q.new_empty(len(q), 64)
        launch(args, out)
        ctx.save_for_backward(*args)
        return out

    @staticmethod
    def backward(ctx, dy, dc):
        args = ctx.saved_tensors
        q, k, v, _, _, bias = args
        dq, dk, dv, db = [torch.zeros_like(t) for t in (q, k, v, bias)]
        # Gradients into shared KV slots must accumulate across all queries.
        launch(args, (dq, db), (dy.contiguous(), dc.contiguous(), dq, dk, dv, db))
        return dq, dk, dv, None, None, db


def reference(q, k, v, idx, dist, bias):
    rows = idx.long().clamp(0, len(k) - 1)
    keys, values = k[rows], v[rows]
    tau = q.new_tensor([64, 128, 256, 512])
    decay = torch.exp2(-dist[..., None] / tau)
    a, b = (keys * q[:, None]).chunk(2, -1)
    logits = (a.sum(-1) + decay * b.sum(-1)) * 0.125 + bias
    valid = (idx >= 0) & (idx < len(k))
    w = logits.masked_fill(~valid[..., None], -1e30).softmax(1) * valid[..., None]
    parts = w[..., None] * values
    return parts.sum(1), parts[:, 65:, 0].sum(1)


def read(q, k, v, idx, dist, bias, native=True):
    """[N,4,64] queries, [T,4,64] KV, [N,65 or 81] signed indices, -1 for padding."""
    n = len(q)
    if (
        not n
        or q.shape != (n, 4, 64)
        or not len(k)
        or k.shape != (len(k), 4, 64)
        or k.shape != v.shape
        or idx.shape not in ((n, 65), (n, 81))
        or idx.shape != dist.shape
        or bias.shape != (*idx.shape, 4)
        or any(x.device != q.device for x in (k, v, idx, dist, bias))
    ):
        raise ValueError("invalid reader shapes or devices")
    args = tuple(
        x.contiguous()
        for x in (
            q.float(),
            k.float(),
            v.float(),
            idx.int(),
            dist.float(),
            bias.float(),
        )
    )
    if native and q.device.type in ("cuda", "mps"):
        return Native.apply(*args)
    # Bound temporary gathers even when testing a complete 8k document.
    parts = [
        reference(args[0][i : i + 64], *args[1:3], *(a[i : i + 64] for a in args[3:]))
        for i in range(0, n, 64)
    ]
    return tuple(torch.cat(t) for t in zip(*parts))
