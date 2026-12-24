"""Four bounded disk lookups. Mirrors Model.route40 with float32 host arithmetic."""
import numpy as np
import regions as reg
from group33 import Grouped, PAGE, RECORD
from stream35 import SparseStream


def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def address(key,state,widths=reg.WIDE[:3]):
    # Dot products in int32 before modulo. The state table uses its original sign bits.
    packed=reg.quant(key[...,-96:][...,None,:])
    h=(packed*reg._COEFF).sum(-1,dtype=np.int32) % np.asarray(widths)
    fourth=np.packbits(state[...,48:64]>=0,axis=-1,bitorder="little").view("<u2")&16383
    return np.concatenate([h,fourth],-1)


def compact(key,dynamic):
    if not dynamic:
        return reg.quant(key[...,:96])
    pair=key[...,:288].reshape(*key.shape[:-1],3,96)[...,1:,-24:]
    pair=pair/np.maximum(np.linalg.norm(pair,axis=-1,keepdims=True),1e-12)*0.5
    return reg.quant(np.concatenate([key[...,:96],pair.reshape(*key.shape[:-1],48)],-1))


class Store42(Grouped):
    def __init__(self,folder,model):
        super().__init__(folder)
        self.lanes=np.zeros(81920,np.uint8)
        self.dynamic=model.dynamic
        self.widths=model.widths
        self.offsets=tuple(int(n) for n in np.cumsum((0,)+self.widths))
        if self.dynamic:
            self.query,self.sim,self.bias=[p.detach().cpu().float().numpy().copy()
                for p in (model.query_gate,model.sim_gate,model.mix_bias)]

    def put_many(self, items):
        assert len(items) <= 64
        groups = {}
        for j, addr, k, h in items:
            assert j == self.nkeys and j + 1 < self.nkv
            a=int(addr[0])
            lane=int(self.lanes[a])
            self.lanes[a]=(lane+1)%3
            for i in (lane,3):
                a=addr[i]
                groups.setdefault(self.bucket(i, a), []).append((j + 1, k, h))
            self.nkeys += 1
        order = sorted(groups, key=lambda z: not self.cursor[z])
        pages = np.asarray(order, np.int64)
        live = sum(bool(self.cursor[z]) for z in order)
        self.transfer(0, pages[:live])
        view = np.frombuffer(self.buffer, dtype=RECORD, count=16 * len(order)).reshape(
            -1, 16
        )
        if len(order) > live:
            self.buffer[live * PAGE : len(order) * PAGE] = bytes(
                (len(order) - live) * PAGE
            )
        for row, coord in enumerate(order):
            c = int(self.cursor[coord])
            for pos, k, h in groups[coord]:
                slot = c % 16
                view["position"][row, slot] = pos
                view["key"][row, slot] = k[:96]
                if k.size > 96:
                    view["pad"][row, slot, :k.size - 96] = k[96:].view(np.uint8)
                view["history"][row, slot] = h
                c = slot + 1
            self.cursor[coord] = c
        self.transfer(0, pages, True)

    def bucket(self,i,a):
        return self.offsets[i]+int(a)

    def prepare_keys(self,key,hist):
        return address(key,hist,self.widths),compact(key,self.dynamic),reg.quant(hist)

    def search(self,t,key,ask):
        assert self.nkeys==max(t-65,0) and self.nkv==t
        flat=self.records(address(key,ask,self.widths)).reshape(-1)
        rows=flat[np.argsort(-flat["position"],kind="stable")]
        ids=rows["position"].copy()-1
        ids[1:]=np.where(ids[1:]==ids[:-1],-1,ids[1:])
        k=compact(key,self.dynamic).astype(np.float32)/256
        a=reg.quant(ask).astype(np.float32)/256
        hist=(rows["history"]*a).sum(-1)/256
        loc=(rows["key"]*k[:96]).sum(-1)/256
        if self.dynamic:
            p=rows["pad"][:,:48].view(np.int8)
            others=(p*k[96:]).reshape(-1,2,24).sum(-1)/64
            sims=np.column_stack([loc,others])
            prior=self.query@a+self.bias
            mix=softmax(prior+sims@self.sim.T)
            loc=(sims*mix).sum(-1)
        scores=4*loc+hist
        scores[ids<0]=-1e4
        pick=reg.choose(ids,scores)
        valid=pick>=0
        chosen=np.where(valid,ids[pick],-1)
        kv=self.values(chosen)
        logits=48*loc+np.logaddexp(0,18*(hist-self.threshold))
        logits[ids<0]=-1e4
        shifted=logits-logits.max()
        conf=shifted[pick]-np.log(np.exp(shifted).sum())+24*(loc[pick]-1)
        return chosen,np.where(valid,conf,0).astype(np.float32),kv


def open_stream(net,kind,tmp,cache=False,tile=512):
    assert kind=="sparse" and not cache
    if not hasattr(net,"local_keys"):
        return SparseStream(net,Grouped(tmp),tile=tile,prefetch=True)
    return SparseStream(net,Store42(tmp,net),tile=tile,prefetch=True)
