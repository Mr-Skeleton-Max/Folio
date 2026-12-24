"""Inference only. Hoist static symbol projections; optionally test the native incremental kernel."""

import torch
import torch_npu
from stack import norm, linear
from stream44 import Cache
import torch.nn.functional as F
from types import MethodType


class Flash(Cache):
    def apply(self, q, k, v):
        if q.shape[1] != 1:
            return super().apply(q, k, v)
        a = self.layout
        q, k = a.pos.rotate(q), a.pos.rotate(k)
        if self.k is not None:
            k = torch.cat((self.k, k), 1)
            v = torch.cat((self.v, v), 1)
        self.k = k.index_select(1, a.keep)
        self.v = v.index_select(1, a.keep)
        qc, qp = q.chunk(2, -1)
        kc, kp = k.chunk(2, -1)
        qq = torch.cat((qc * a.qscale, qp * a.left), -1)
        kk = torch.cat((kc, kp * a.right), -1)
        return torch_npu.npu_incre_flash_attention(
            qq.view(1, 1, 256),
            kk.view(1, -1, 256),
            v.view(1, -1, 256),
            num_heads=4,
            scale_value=0.125,
            input_layout="BSH",
            num_key_value_heads=4,
        ).view(1, 1, 4, 64)


def lower(self, ids, pos):
    if len(ids) != 1:
        return self.original_features(ids, pos)
    if not self.incremental:
        if self.trail is not None:
            self.shallow.set_trail(self.trail)
        self.incremental = True
    token = int(ids[0])
    x = self.emb.narrow(0, token, 1)[None]
    phrase = self.phrase(token)
    mixed = F.linear(phrase, self.mixweights)
    codes = F.normalize(mixed[:, :, :384].view(1, 4, 96).float(), dim=-1)
    hist = codes[:, 3:]
    mem = self.recall(token, hist)
    z = (
        x
        + mixed[:, :, 384:] * 0.04
        + linear(mem.bfloat16(), self.layers[0].read) * 0.25
    )
    self.cache[1].layout = self.active.prepare(pos, ids)
    h = (
        self.front.ledger(z, self.cache[1])
        if hasattr(self, "front")
        else self.layers[1](z, self.cache[1])
    )
    pair = self.pooling(h, hist, mem)
    data = torch.cat((codes[:, :3].reshape(1, 288), pair[0]), 1).cpu().numpy()
    return h, (data[:, :288], data[:, 288:384], data[:, 384:])


def phrase(self, token):
    val = self.table.narrow(0, token, 1)[None]
    if self.recent is None:
        self.recent = val.new_zeros((1, 7, 32))
    z = torch.cat((self.recent, val), 1)
    self.recent = z[:, 1:]
    return z.view(1, 1, 256)


@torch.no_grad()
def attach(engine, flash):
    a, b = engine.a, engine.b
    a.emb = a.model.net.embed.weight.bfloat16()
    for e in (a, b):
        e.table = linear(norm(a.emb, e.model.unit), e.model.reduce)
        e.phrase = MethodType(phrase, e)
        if flash:
            e.cache[1] = Flash()
    a.original_features = a.features
    a.features = MethodType(lower, a)
