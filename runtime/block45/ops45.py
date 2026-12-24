"""Incremental-only U4 FP32 state operators. Each session owns its writable buffers."""

import ctypes
from functools import lru_cache
from pathlib import Path
import torch
from torch.nn import functional as F
from fusion35 import launch
from train44 import kernels
from stack import norm


@lru_cache(1)
def ops():
    ref = kernels().aclrtlaunch_pick44
    lib = ctypes.CDLL(str(Path(__file__).parent / "ascend/libledger45.so"))
    for op in (lib.aclrtlaunch_times45, lib.aclrtlaunch_pool45):
        op.argtypes = ref.argtypes
        op.restype = ref.restype
    return lib


class Shallow:
    @torch.no_grad()
    def __init__(self, m):
        self.m = m
        layer = m.net.layers[0]
        assert (
            m.variant == "u4"
            and not m.training
            and m.window == 24
            and not layer.intervene
        )
        self.params = F.pad(
            torch.cat(
                [
                    p.flatten()
                    for p in (
                        layer.rate().flatten(),
                        layer.base,
                        layer.slope,
                        layer.base.new_zeros(2),
                        layer.judge[0].weight,
                        layer.judge[0].bias,
                        layer.judge[2].weight,
                        layer.judge[2].bias,
                    )
                ]
            ),
            (0, 7),
        )
        assert self.params.shape == (1264,)
        self.raw = self.params.new_zeros(32000 * 480)
        self.matrix = [
            self.raw[: 32000 * 384].view(-1, 4, 96),
            self.raw[32000 * 384 :].view(-1, 1, 96),
        ]
        self.buffer = torch.cat(
            [
                self.params.new_zeros(4600),
                m.sign.flatten(),
                m.lag.flatten(),
                F.pad(m.affinity.weight.flatten(), (0, 2)),
            ]
        )
        assert self.buffer.numel() == 6960
        self.projection = F.pad(
            torch.cat((m.second.weight, m.gate.weight), 0).bfloat16(), (0, 0, 0, 6)
        )
        assert self.projection.shape == (104, 256)
        self.times = ops().aclrtlaunch_times45
        self.pool = ops().aclrtlaunch_pool45

    def set_trail(self, trail):
        self.buffer[:4600].view(23, 200)[:, :194].copy_(trail.view(23, 194))

    def trail(self):
        return self.buffer[:4600].view(1, 23, 200)[:, :, :194].contiguous()

    def recall(self, token, hist):
        assert 0 <= token < 32000 and hist.shape == (1, 1, 96)
        inp = torch.cat((hist.flatten(), self.params))
        out = torch.empty_like(hist)
        launch(self.times, inp, self.raw, out, 1, token)
        return out

    def pooling(self, h, hist, mem):
        z = F.linear(norm(h, self.m.unit), self.projection).float()
        inp = torch.cat((hist, mem, z), -1)
        assert inp.shape == (1, 1, 296)
        y = inp.new_empty((1, 1, 192))
        launch(self.pool, inp, self.buffer, y, 1, 0)
        return y
