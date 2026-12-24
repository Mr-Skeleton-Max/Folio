"""Causal 8/6/4 content addresses plus one history table. Four-page joint reader."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

import fast35
from model35 import Sparse
from network import select

KINDS = ("static", "dynamic", "adaptive", "equal")


class Model(Sparse):
    def __init__(self, variant, seed=3501):
        super().__init__(seed)
        assert variant in KINDS
        self.variant = variant
        self.widths = (81920, 81920, 81920) if variant == "equal" else (196608, 32768, 16384)
        assert sum(self.widths) + 16384 == 262144
        assert all(self.widths[0] % n == 0 for n in self.widths)
        self.dynamic = variant != "static"
        age = torch.arange(7, -1, -1).float()
        support = torch.tensor([8, 6, 4])[:, None]
        self.register_buffer("support", (age < support).float())
        self.register_buffer("age", age)
        if self.dynamic:
            # Each candidate has three similarities. A query and candidate dependent
            # softmax interpolates them. Start with a preference for the longest key.
            self.query_gate = nn.Parameter(torch.zeros(3, 96))
            self.sim_gate = nn.Parameter(torch.eye(3) * 3)
            self.mix_bias = nn.Parameter(torch.tensor([1.5, 0., -0.5]))
        if variant == "adaptive":
            # Continuous span parameters within the hard causal support.
            self.reach = nn.Parameter(torch.tensor([6.5, 4.5, 2.5]))

    def taps(self):
        if self.variant == "adaptive":
            return self.support * torch.sigmoid(2 * (self.reach[:, None] - self.age))
        return self.support

    def local_keys(self, phrase):
        # One stacked GEMM, common learned projection. Each scale is normalized separately.
        bands = self.taps()[:, None, :, None]
        weights = self.first.weight.reshape(1, 96, 8, 32) * bands
        z = F.linear(phrase, weights.reshape(288, 256).to(phrase.dtype))
        return F.normalize(z.float().unflatten(-1, (3, 96)), dim=-1).flatten(-2)

    def addresses(self, keys, history, ask, q):
        b, t, _ = keys.shape
        quant = (keys.reshape(b,t,3,96)*256).round().clamp(-127,127)
        lo = (quant * self.lo).sum(-1)
        hi = (quant * self.hi).sum(-1).remainder(self.widths[0] // 256)
        local = (lo + hi * 256).remainder(self.moduli)
        def state(x):
            return ((x[...,48:62] >= 0).float() * self.bits[3,:14]).sum(-1,keepdim=True)
        write = torch.cat([local,state(history)],-1)
        read = torch.cat([local.index_select(1,q),state(ask)],-1)
        # Exploration of signed bit neighbours is only meaningful in the state table.
        return write, read, ask[...,48:64].unsqueeze(2)

    def route40(self, keys, history, ask, q):
        with torch.no_grad():
            ids = fast35.mask_candidates(self,keys,history,ask,q)
        self.candidates=ids
        safe=ids.clamp_min(0)
        sim=(select(self.quant(history),safe)*self.quant(ask)[:,:,None]).sum(-1)
        k=keys[...,:96]
        if self.dynamic:
            # Store two 24-byte companions in the 56 unused bytes of each existing record.
            small=keys.unflatten(-1,(3,96))[...,1:,-24:]
            short=F.normalize(small,dim=-1)*0.5
            k=torch.cat([k,short.flatten(-2)],-1)
        codes=self.quant(k)
        products=select(codes,safe)*codes.index_select(1,q)[:,:,None]
        loc=products[...,:96].sum(-1)
        if self.dynamic:
            sims=torch.stack([loc,4*products[...,96:120].sum(-1),4*products[...,120:].sum(-1)],-1)
            prior=F.linear(self.quant(ask),self.query_gate,self.mix_bias)
            mix=(prior[:,:,None]+F.linear(sims,self.sim_gate)).softmax(-1)
            loc=(mix*sims).sum(-1)
        slots=fast35.pick(ids,4*loc.detach()+sim.detach())
        logits=(48*loc+F.softplus(18*(sim-self.threshold))).masked_fill(ids<0,-1e4)
        ix=slots.clamp_min(0)
        chosen=ids.gather(-1,ix).masked_fill(slots<0,-1)
        conf=logits.log_softmax(-1).gather(-1,ix)+24*(loc.gather(-1,ix)-1)
        return chosen,conf


def enable(model, config="route"):
    fast35.enable(model,config)
    model.moduli=torch.tensor(model.widths,dtype=torch.float32,device=model.unit.device)
    model.locate35=model.route40
    return model
