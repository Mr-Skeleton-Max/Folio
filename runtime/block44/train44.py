"""U4-specific NPU route. Model tensors and state_dict keys remain unchanged."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
from types import MethodType
import torch
from torch.nn import functional as F
from network import select
import fast35
from fusion35 import launch, library


@lru_cache(None)
def kernels():
    library()
    lib = C.CDLL(str(Path(__file__).parent / "ascend/libledger44.so"))
    for fn in (lib.aclrtlaunch_route44, lib.aclrtlaunch_pick44):
        fn.argtypes = [
            C.c_uint32,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_uint32,
            C.c_uint32,
        ]
        fn.restype = C.c_uint32
    return lib


def local_keys(self, phrase, *, normalize=F.normalize):
    # For U4 the address vector and the last scoring vector are identical.
    weights = self.first.weight.reshape(1, 96, 8, 32) * self.support[:3, None, :, None]
    z = F.linear(phrase, weights.reshape(288, 256).to(phrase.dtype))
    return normalize(z.float().unflatten(-1, (3, 96)), dim=-1).flatten(-2)


@torch.no_grad()
def candidates(self, keys, history, ask, q):
    b, t, _ = keys.shape
    if (self.training and self.explore) or t % 256 or t > 8192 or t == 0:
        return fast35.mask_candidates(self, keys, history, ask, q)
    quant = (keys[..., -96:] * 256).round().clamp(-127, 127)
    lo = (quant * self.lo).sum(-1)
    hi = (quant * self.hi).sum(-1).remainder(320)
    loc = (lo + 256 * hi).remainder(81920)

    def sign(v):
        return ((v[..., 48:62] >= 0).float() * self.bits[3, :14]).sum(-1)

    req = F.pad(
        torch.stack(
            (loc.index_select(1, q), sign(ask), q.float()[None].expand(b, -1)), -1
        ),
        (0, 5),
    )
    out = loc.new_empty((b, len(q), 64))
    launch(
        kernels().aclrtlaunch_route44,
        torch.stack((loc, sign(history)), 1),
        req.contiguous(),
        out,
        b * len(q),
        t | (len(q) << 14),
    )
    return out.long()


@torch.no_grad()
def pick(ids, score):
    b, n, w = ids.shape
    assert w <= 160 and w % 8 == 0
    out = score.new_empty((b, n, 8))
    launch(
        kernels().aclrtlaunch_pick44,
        ids.float().contiguous(),
        score.contiguous(),
        out,
        b * n,
        w,
    )
    return out[..., :4].long()


def route(self, keys, history, ask, q):
    ids = candidates(self, keys, history, ask, q)
    self.candidates = ids
    safe = ids.clamp_min(0)
    a = self.quant(ask)
    sim = (select(self.quant(history), safe) * a[:, :, None]).sum(-1)
    small = F.normalize(keys.unflatten(-1, (3, 96))[..., 1:, -24:], dim=-1) * 0.5
    codes = self.quant(torch.cat((keys[..., :96], small.flatten(-2)), -1))
    prod = select(codes, safe) * codes.index_select(1, q)[:, :, None]
    sims = torch.stack(
        (
            prod[..., :96].sum(-1),
            4 * prod[..., 96:120].sum(-1),
            4 * prod[..., 120:].sum(-1),
        ),
        -1,
    )
    prior = F.linear(a, self.query_gate, self.mix_bias)
    mix = (prior[:, :, None] + F.linear(sims, self.sim_gate)).softmax(-1)
    loc = (mix * sims).sum(-1)
    slots = pick(ids, 4 * loc.detach() + sim.detach())
    logits = (48 * loc + F.softplus(18 * (sim - self.threshold))).masked_fill(
        ids < 0, -1e4
    )
    ix = slots.clamp_min(0)
    chosen = ids.gather(-1, ix).masked_fill(slots < 0, -1)
    conf = logits.log_softmax(-1).gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
    return chosen, conf


def optimize(model):
    if getattr(model, "variant", None) != "u4" or not getattr(
        model, "all_device", False
    ):
        raise ValueError("load U4 with the parallel route enabled")
    kernels()
    model.local_keys = MethodType(local_keys, model)
    model.locate35 = MethodType(route, model)
    return model
