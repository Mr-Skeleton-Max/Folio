"""Incremental implementations of the same sparse and dense training paths."""

import math
import copy
import numpy as np
import torch
from torch.nn import functional as F
from stream33 import Stream, Positions, LayerCache
from stack import norm, linear


class SparseStream(Stream):
    def features(self, ids, pos):
        m = self.model
        x = m.net.embed(ids[None].to(self.dev)).bfloat16()
        r = linear(norm(x, m.unit), m.reduce)
        r = (
            F.pad(r, (0, 0, 7, 0))
            if self.recent is None
            else torch.cat((self.recent, r), 1)
        )
        self.recent = r[:, -7:].clone()
        phrase = torch.cat([r[:, i : i + len(ids)] for i in range(8)], -1)
        key = (m.local_keys(phrase) if hasattr(m, "local_keys")
               else F.normalize(linear(phrase, m.first).float(), dim=-1))
        hist = F.normalize(
            linear(F.pad(phrase[:, :, :224], (0, 32)), m.write).float(), dim=-1
        )
        self.cache[1].layout = self.active.prepare(pos, ids)
        if self.active.scale > 1.0:
            origin = (self.t // self.tile + 1) * self.tile - 1
            at = pos.pos.to(self.dev)
            self.active.left = (
                torch.exp2((origin - at[:, None]) / self.tau) * self.active.scale
            ).bfloat16()[None, :, :, None]
            # Mask.prepare reuses the host scale until the next 64-token boundary.
            self.cache[1].layout = copy.copy(self.active)
            self.cache[1].layout.scale = torch.full(
                (), self.active.scale, device=self.dev, dtype=torch.bfloat16
            )
        if not hasattr(self, "matrix"):
            self.matrix = [hist.new_zeros((32000, d, 96)) for d in (4, 1)]
        mem = m.streaming(ids, hist, self.matrix)
        z = (
            x
            + linear(phrase, m.mix) * 0.04
            + linear(mem.bfloat16(), self.layers[0].read) * 0.25
        )
        h = self.layers[1](z, self.cache[1])
        # A full-sequence fused training method does not carry the 23-position trail.
        align = getattr(m, "stream_align", m.align)
        history, ask, self.trail = align(h, hist, mem, self.trail)
        return h, np.split(
            torch.cat([key, history, ask], -1)[0].cpu().numpy(), [-192, -96], axis=-1
        )


class FullCache(LayerCache):
    def __init__(self):
        super().__init__()
        self.capacity = 0
        self.length = 0

    def apply(self, q, k, v):
        import torch_npu

        layout = self.layout
        q = layout.pos.rotate(q)
        k = layout.pos.rotate(k)
        stop = self.length + k.size(1)
        if stop > self.capacity:
            self.capacity = ((stop + 4095) // 4096) * 4096
            a, b = [k.new_empty((1, self.capacity, 4, 64)) for _ in range(2)]
            if self.length:
                a[:, : self.length].copy_(self.k[:, : self.length])
                b[:, : self.length].copy_(self.v[:, : self.length])
            self.k, self.v = a, b
        self.k[:, self.length : stop].copy_(k)
        self.v[:, self.length : stop].copy_(v)
        self.length = stop
        qc, qp = q.chunk(2, -1)
        kc, kp = self.k[:, :stop].chunk(2, -1)
        query = torch.cat([qc * layout.scale, qp * layout.left], -1)
        key = torch.cat([kc, kp * layout.right], -1)
        if q.size(1) == 1:
            # Decode using native attention without a quadratic mask.
            return torch_npu.npu_fusion_attention(
                query.reshape(1, 1, 256),
                key.reshape(1, -1, 256),
                self.v[:, :stop].reshape(1, -1, 256),
                4,
                "BSH",
                scale=0.125,
                keep_prob=1.0,
                inner_precise=1,
            )[0].view_as(q)
        return torch_npu.npu_fusion_attention(
            query.reshape(1, -1, 256),
            key.reshape(1, -1, 256),
            self.v[:, :stop].reshape(1, -1, 256),
            4,
            "BSH",
            atten_mask=layout.valid,
            scale=0.125,
            keep_prob=1.0,
            sparse_mode=1,
            inner_precise=1,
        )[0].view_as(q)


class DenseStream:
    def __init__(self, model):
        self.model = model
        self.t = 0
        self.dev = model.final.device
        self.cache = [FullCache() for _ in range(6)]
        self.tau = (64.0 * 8.0 ** (torch.arange(4) / 3.0)).to(self.dev)

    def close(self):
        pass

    @torch.no_grad()
    def step(self, ids, decode=True):
        ids = torch.as_tensor(ids, dtype=torch.long).flatten()
        b = len(ids)
        assert b == 1 or b == 64 and self.t % 64 == 0
        position = torch.arange(self.t, self.t + b)
        self.pos = Positions(position, self.dev, 512)
        self.scale = max(1.0, math.log((self.t // 64 + 1) * 64) / math.log(2048))
        org = (self.t // 512 + 1) * 512 - 1
        self.left = (
            torch.exp2((org - position.to(self.dev)[:, None]) / self.tau) * self.scale
        ).bfloat16()[None, :, :, None]
        self.scale = torch.full((), self.scale, device=self.dev, dtype=torch.bfloat16)
        self.right = torch.exp2(
            (torch.arange(self.t + b, device=self.dev)[:, None] - org) / self.tau
        ).bfloat16()[None, :, :, None]
        if b > 1:
            self.valid = (torch.arange(self.t + b)[None, :] > position[:, None])[
                None, None
            ].to(self.dev)
        x = self.model.embed(ids[None].to(self.dev)).bfloat16()
        for layer, cache in zip(self.model.layers, self.cache):
            cache.layout = self
            x = layer(x, cache)
            cache.layout = None
        self.t += b
        if decode:
            return (
                linear(norm(x, self.model.final), self.model.embed).float(),
                None,
                None,
                None,
            )

    def prefill(self, ids):
        for i in range(0, len(ids) // 64 * 64, 64):
            self.step(ids[i : i + 64], False)
        for v in ids[len(ids) // 64 * 64 :]:
            self.step([v], False)
