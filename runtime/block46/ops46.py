"""Incremental U4 attention. BF16 state, FP32 softmax and accumulation."""

import ctypes
from functools import lru_cache
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from train44 import kernels
from fusion35 import launch
from stream44 import Cache


@lru_cache(1)
def ops():
    proto = kernels().aclrtlaunch_pick44
    lib = ctypes.CDLL(str(Path(__file__).parent / "ascend/libledger46.so"))
    for fn in [lib.aclrtlaunch_local46, lib.aclrtlaunch_joint46]:
        fn.argtypes = proto.argtypes
        fn.restype = proto.restype
    return lib


@lru_cache(4)
def scale_table(device):
    tau = 64.0 * 8.0 ** (torch.arange(4) / 3.0)
    phase = 511 - torch.arange(512)
    age = phase[:, None] + 64 - torch.arange(65)
    scales = torch.cat((phase[:, None], -age), 1)
    return (
        F.pad(torch.exp2(scales[:, None, :] / tau[:, None]), (0, 14))
        .bfloat16()
        .to(device)
    )


def local(q, k, v, cs, scales, state):
    assert q.shape == k.shape == v.shape == (1, 1, 4, 64) and state.shape == (
        4,
        2,
        64,
        64,
    )
    assert (
        q.dtype == state.dtype == torch.bfloat16
        and cs.shape == (2, 1, 4, 16)
        and scales.shape == (4, 80)
    )
    x = torch.cat(
        (q.flatten(), k.flatten(), v.flatten(), cs.flatten(), scales.flatten())
    )
    out = torch.empty_like(q)
    launch(
        ops().aclrtlaunch_local46,
        x.view(torch.float32),
        state.view(torch.float32),
        out.view(torch.float32),
        4,
        0,
    )
    return out


class Window(Cache):
    def __init__(self):
        super().__init__()
        self.state = None
        self.fused_window = True

    def unpack(self):
        if self.state is not None:
            self.k, self.v = (
                z.transpose(0, 1)[None].contiguous() for z in self.state.unbind(1)
            )
            self.state = None

    def apply(self, q, k, v):
        if q.size(1) != 1 or not hasattr(self.layout, "factors46"):
            self.unpack()
            return super().apply(q, k, v)
        if self.state is None:
            self.state = torch.stack(
                (self.k[0].transpose(0, 1), self.v[0].transpose(0, 1)), 1
            ).contiguous()
            self.k = self.v = None
        return local(q, k, v, self.layout.cs, self.layout.factors46, self.state)


def constants(m):
    assert m.fixed_reader
    tau = 64.0 * 8.0 ** (torch.arange(4) / 3.0)
    p = torch.cat(
        (m.cold, m.scale_conf, m.offset, (-math.log(2.0) / tau).to(m.unit.device))
    )
    assert p.numel() == 16
    return F.pad(p, (0, 4))


def joint(q, kv, chosen, conf, params, t):
    assert (
        64 <= t < 2**32
        and q.shape == (1, 1, 4, 64)
        and q.dtype == kv.dtype == torch.bfloat16
    )
    assert kv.shape == (1, 81, 512) and chosen.shape == conf.shape == (1, 1, 4)
    assert (
        chosen.dtype == torch.long
        and conf.dtype == torch.float32
        and params.numel() == 20
    )
    x = torch.cat(
        (
            q.flatten().view(torch.float32),
            chosen.flatten().view(torch.float32),
            conf.flatten(),
            params,
        )
    )
    out = x.new_empty(320)
    launch(ops().aclrtlaunch_joint46, x, kv.view(torch.float32), out, 4, t)
    return out[:256].view(1, 1, 4, 64).bfloat16(), out[256:].view(1, 1, 64)
