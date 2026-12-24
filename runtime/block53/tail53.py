"""Queue the Ledger and reader projections and FFNs on an existing SWA workspace."""

from functools import lru_cache
from pathlib import Path
import ctypes as C
import torch
from torch.nn import functional as F


@lru_cache(None)
def op():
    f = C.CDLL(str(Path(__file__).parent / "serve/libtail53.so")).tail53
    f.argtypes = [C.c_void_p] * 6 + [C.c_int]
    f.restype = C.c_int
    return f


class Tail:
    def __init__(self, e, index, upper):
        m = e.model
        self.upper = upper
        self.stack = e.stack
        l = e.layers[index]
        self.weights = (
            l.attn,
            l.qkv.weight,
            l.q,
            l.k,
            l.out.weight,
            l.ffn,
            l.gate.weight,
            l.down.weight,
            m.net.final.bfloat16(),
        )
        self.ptr = (C.c_void_p * 9)()
        for i, (w, dims) in enumerate(
            zip(
                self.weights,
                (
                    (256,),
                    (768, 256),
                    (64,),
                    (64,),
                    (256, 256),
                    (256,),
                    (1408, 256),
                    (256, 704),
                    (256,),
                ),
            )
        ):
            assert (
                w.shape == dims
                and w.is_contiguous()
                and w.dtype == torch.bfloat16
                and w.device == e.dev
            )
            self.ptr[i] = w.data_ptr()
        self.func = op()
        self.gain = m.gain
        if upper and index == -1:
            v = m.net.embed.weight
            self.vocab = torch.cat(
                [0.16 * F.normalize(v[:, :64].float(), dim=-1), v[:, 64:]], -1
            ).bfloat16()

    def call(self, x, y, mode):
        assert (
            x.is_contiguous() and x.shape == (1, 1, 256) and x.dtype == torch.bfloat16
        )
        if y is not None:
            assert y.numel() == 256 and y.dtype == x.dtype and y.device == x.device
            y = y.contiguous()
        result = x.new_empty((3, 1, 1, 256) if mode == 0 else (mode, 1, 1, 256))
        rc = self.func(
            x.data_ptr(),
            None if y is None else y.data_ptr(),
            result.data_ptr(),
            self.stack.buf.data_ptr(),
            self.stack.work.data_ptr(),
            self.ptr,
            mode,
        )
        if rc:
            raise RuntimeError(f"tail dispatch returned {rc}")
        return result

    def project(self, x):
        return self.call(x, None, 0).view(3, 1, 1, 4, 64).unbind(0)

    def ledger(self, x, cache):
        y = cache.apply(*self.project(x))
        return self.call(x, y, 1)[0]

    def combine(self, x, y, remote):
        residual, z = self.call(x, y, 2).unbind(0)
        z = (z.float() + F.pad(remote * self.gain / 0.16, (0, 192))).bfloat16()
        return F.linear(z, self.vocab).float() if self.upper else (z, residual)
