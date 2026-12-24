"""Single stream, one request-owned set of SWA weights, scratch and KV."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
import torch
from ops46 import ops


@lru_cache(1)
def library():
    ops()
    lib = C.CDLL(str(Path(__file__).parent / "ascend/libstack47.so"))
    lib.stack47.argtypes = [C.c_void_p] * 8 + [C.c_int]
    lib.stack47.restype = C.c_int
    return lib


class Stack47:
    def __init__(self, engine, mode="queue"):
        assert mode in ("queue", "addnorm")
        self.fuse = int(mode == "addnorm")
        self.launch = library().stack47
        self.window = ops().aclrtlaunch_local46
        self.cache = engine.cache[2:5]
        self.dev = engine.dev
        self.weights = []
        self.ptr = (C.c_void_p * 27)()
        for i, l in enumerate(engine.layers[2:5]):
            ws = (
                l.attn,
                l.qkv.weight,
                l.q,
                l.k,
                l.out.weight,
                l.ffn,
                l.gate.weight,
                l.down.weight,
            )
            for j, (w, shape) in enumerate(
                zip(
                    ws,
                    (
                        (256,),
                        (768, 256),
                        (64,),
                        (64,),
                        (256, 256),
                        (256,),
                        (1408, 256),
                        (256, 704),
                    ),
                )
            ):
                assert (
                    w.shape == shape
                    and w.dtype == torch.bfloat16
                    and w.device == self.dev
                    and w.is_contiguous()
                )
                self.weights.append(w)
                self.ptr[9 * i + j] = w.data_ptr()
        self.buf = torch.empty(8192, dtype=torch.bfloat16, device=self.dev)
        self.work = torch.empty(20 * 1024 * 1024, dtype=torch.uint8, device=self.dev)

    def __call__(self, x, pos):
        assert (
            x.shape == (1, 1, 256) and x.is_contiguous() and x.dtype == torch.bfloat16
        )
        assert (
            x.device == self.dev
            and pos.cs.shape == (2, 1, 4, 16)
            and pos.factors46.shape == (4, 80)
        )
        for i, c in enumerate(self.cache):
            if c.state is None:
                c.state = torch.stack(
                    (c.k[0].transpose(0, 1), c.v[0].transpose(0, 1)), 1
                ).contiguous()
                c.k = c.v = None
                assert (
                    c.state.shape == (4, 2, 64, 64) and c.state.dtype == torch.bfloat16
                )
            # A one-token prefill tail can repack the cache outside this call.
            # Pass the currently owned allocation even when state is already packed.
            self.ptr[9 * i + 8] = c.state.data_ptr()
        y = torch.empty_like(x)
        code = self.launch(
            self.window,
            x.data_ptr(),
            pos.cs.data_ptr(),
            pos.factors46.data_ptr(),
            y.data_ptr(),
            self.buf.data_ptr(),
            self.work.data_ptr(),
            self.ptr,
            self.fuse,
        )
        if code:
            raise RuntimeError(f"stack47 dispatch {code}")
        return y
