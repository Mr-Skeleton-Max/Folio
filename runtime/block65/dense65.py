"""Exact causal 12-layer reference, attention via torch_npu fusion.
Split-Horizon relative factors change only once per 512-query tile.
At distances above 136*512 the BF16 right multiplier rounds to zero for every head.
"""
import math,torch,torch_npu
from stack import norm,linear
from stream33 import Positions
from stream35 import DenseStream
from test61 import emit

SPAN=512*136
class Cache:
    def __init__(self):
        self.cap=0
    def apply(self,q,k,v):
        t=self.layout
        start=t.t
        stop=start+q.size(1)
        if stop>self.cap:
            self.cap=max(8192,self.cap*2)
            nk,nv=[k.new_empty((1,self.cap,4,64)) for _ in range(2)]
            if start:
                nk[:,:start].copy_(self.k)
                nv[:,:start].copy_(self.v)
            self.k,self.v=nk,nv
            if not start:
                self.raw=k.new_empty((1,SPAN,4,32))
        q=t.pos.rotate(q)
        k=t.pos.rotate(k)
        self.k[:,start:stop].copy_(k)
        self.v[:,start:stop].copy_(v)
        self.raw[:,start%SPAN:start%SPAN+q.size(1)].copy_(k[...,32:])
        # Keep unscaled positional keys in a ring. Update the cached far
        # boundary once per tile, with no change to content or value channels.
        if start%512==0:
            left=max(0,start+512-SPAN)
            if left: self.k[:,left-512:left,: ,32:].zero_()
            slot=left%SPAN
            count=stop-left
            n=min(count,SPAN-slot)
            self.k[:,left:left+n,:,32:].copy_(self.raw[:,slot:slot+n]*t.right[:,:n])
            if n<count:
                self.k[:,left+n:stop,:,32:].copy_(self.raw[:,:count-n]*t.right[:,n:count])
        else:
            self.k[:,start:stop,:,32:].copy_(k[...,32:]*t.right[:,-512+start%512:][:,:q.size(1)])
        qc,qp=q.chunk(2,-1)
        query=torch.cat((qc*t.scale,qp*t.left),-1)
        kw=dict(atten_mask=t.mask,sparse_mode=3) if q.size(1)>1 else {}
        return torch_npu.npu_fusion_attention(query.view(1,-1,256),self.k[:,:stop].view(1,-1,256),
            self.v[:,:stop].view(1,-1,256),4,"BSH",scale=0.125,keep_prob=1.,inner_precise=1,**kw)[0].view_as(q)

class Engine(DenseStream):
    def __init__(self,model):
        super().__init__(model)
        self.cache=[Cache() for _ in model.layers]
        self.mask=torch.triu(torch.ones(2048,2048,dtype=torch.bool),diagonal=1).to(self.dev)
        tau=64*8.**(torch.arange(4)/3)
        self.base=torch.exp2(torch.arange(1-SPAN,1)[:,None]/tau).bfloat16()[None,:,:,None].to(self.dev)
        self.mult=torch.exp2(torch.arange(511,-1,-1)[:,None]/tau)[None,:,:,None].to(self.dev)
    def step(self,ids,decode=True):
        ids=torch.as_tensor(ids,dtype=torch.long).flatten()
        a=self.t%512
        n=len(ids)
        assert n+a<=512
        self.pos=Positions(torch.arange(self.t,self.t+n),self.dev,512)
        if a==0: self.right=self.base[:,-min(SPAN,self.t+512):]
        scale=torch.arange(self.t,self.t+n).div(64,rounding_mode='floor').add(1).mul(64).float()
        scale=(scale.log()/math.log(2048)).clamp_min(1)[None,:,None,None].to(self.dev)
        self.left=(self.mult[:,a:a+n]*scale).bfloat16()
        self.scale=scale.bfloat16()
        h=self.model.embed(ids[None].to(self.dev)).bfloat16()
        for layer,c in zip(self.model.layers,self.cache):
            c.layout=self
            h=layer(h,c)
            c.layout=None
        self.t+=n
        if decode: return (linear(norm(h,self.model.final),self.model.embed).float(),None,None,None)
    def prefill(self,ids):
        i=0
        while i<len(ids):
            n=min(512-self.t%512,len(ids)-i)
            self.step(ids[i:i+n],False)
            i+=n
