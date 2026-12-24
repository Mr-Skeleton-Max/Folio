"""Full causal Split Horizon, using the Ascend fused attention pair."""
import torch, torch_npu, math
from horizon import Layout, pos

class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,layout):
        L=q.size(1)
        u=layout.tile
        if getattr(layout,'reuse',None) is not None:
            out,*stats=layout.reuse
            layout.reuse=None
            ctx.layout=layout
            ctx.save_for_backward(q,k,v,out,*stats)
            return out
        ys=[]; ms=[]; ns=[]
        for i in range(0,L,u):
            e=i+u
            kk=layout.keys(k,e)
            y,m,n,*_=torch_npu.npu_fusion_attention(
                q[:,i:e],kk,v[:,:e],4,"BSH",atten_mask=layout.mask,
                scale=.125,keep_prob=1.,sparse_mode=3,inner_precise=1)
            ys.append(y);ms.append(m);ns.append(n)
        out=torch.cat(ys,1)
        ctx.layout=layout
        if getattr(layout,'capture',None) is not None:
            layout.capture.append((out,*ms,*ns))
        ctx.save_for_backward(q,k,v,out,*ms,*ns)
        return out
    @staticmethod
    def backward(ctx,dout):
        q,k,v,out,*stats=ctx.saved_tensors
        layout=ctx.layout
        L=q.size(1)
        u=layout.tile
        gq=torch.empty_like(q)
        gk=torch.zeros_like(k,dtype=torch.float32)
        gv=torch.zeros_like(v,dtype=torch.float32)
        dout=dout.contiguous()
        for j,i in enumerate(range(0,L,u)):
            e=i+u
            kk=layout.keys(k,e)
            dq,dk,dv,_=torch_npu.npu_fusion_attention_grad(
              q[:,i:e],kk,v[:,:e],dout[:,i:e],4,"BSH",
              atten_mask=layout.mask,softmax_max=stats[j],softmax_sum=stats[j+L//u],
              attention_in=out[:,i:e],scale_value=.125,keep_prob=1.,sparse_mode=3,inner_precise=1)
            gq[:,i:e].copy_(dq)
            gv[:,:e].add_(dv)
            gk[:,:e].add_(layout.keys(dk.view(1,e,4,64),e).view(1,e,4,64))
            del kk,dk,dv
        return gq,gk.bfloat16(),gv.bfloat16(),None

class Fused:
    rotate=Layout.rotate
    def __init__(self,t,tile):
        self.tile=tile
        assert t%tile==0
        c,s,tau,_=pos(t,4,64,512)
        self.c,self.s=[a.view(1,t,1,16).bfloat16().npu() for a in (c,s)]
        scale=(torch.arange(64,t+1,64).float().log()/math.log(2048)).clamp_min(1).repeat_interleave(64)[:,None]
        self.scale=scale[None,:,:,None].bfloat16().npu()
        # Shift both factors by reciprocal powers of two, preserving the score.
        shift=tile//2 if tile>=1024 else 0
        a=torch.exp2((tile-1-shift-torch.arange(t).remainder(tile))[:,None]/tau)
        self.left=(a*scale)[None,:,:,None].bfloat16().npu()
        self.right=torch.exp2((torch.arange(1-t,1)+shift).float()[:,None]/tau)[None,:,:,None].bfloat16().npu()
        self.mask=torch.ones((2048,2048),dtype=torch.bool).triu(1).npu()
    def keys(self,k,e):
        kc,kp=k[:,:e].chunk(2,-1)
        return torch.cat([kc,kp*self.right[:,-e:]],-1).view(1,e,256)
    def apply(self,q,k,v):
        qc,qp=q.chunk(2,-1)
        kc,kp=k.chunk(2,-1)
        qq=torch.cat([qc*self.scale,self.rotate(qp)*self.left],-1).view(1,-1,256)
        kk=torch.cat([kc,self.rotate(kp)],-1)
        return Attention.apply(qq,kk,v.view(1,-1,256),self).view_as(q)
