"""Block58 training protocol, evaluated on the matched 12-layer full model."""
import sys, gc, time, hashlib, json, math
from pathlib import Path
import torch, numpy as np
from lm50 import Full
from stack import norm, optimizer, setup, prepare, transfer
from task import corpus
import head54
from flash74 import Fused
head54.size=512
ckpt=Path("block50/exp1/full12-mixed-final.pt")

def emit(**d):
    print(json.dumps(d,allow_nan=False),flush=True)

def build():
    net=Full(12,3501)
    net.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True))
    assert sum(p.numel() for p in net.parameters())==16654080
    return net.train().npu()

class Replay(torch.autograd.Function):
    """Replay linear/pointwise ops only. Never repeat the attention matmuls."""
    @staticmethod
    def forward(ctx,x,layer,layout,*params):
        layout.capture=[]
        z=layer(x,layout)
        assert len(layout.capture)==1
        ctx.layer,ctx.layout=layer,layout
        ctx.save_for_backward(x,*layout.capture.pop())
        layout.capture=None
        return z
    @staticmethod
    def backward(ctx,dz):
        x,*tape=ctx.saved_tensors
        x=x.detach().requires_grad_(True)
        ctx.layout.reuse=tape
        with torch.enable_grad():
            out=ctx.layer(x,ctx.layout)
        assert ctx.layout.reuse is None
        dx,*dp=torch.autograd.grad(out,(x,*ctx.layer.parameters()),dz)
        return dx,None,None,*dp

def objective(net,raw,layout,replay,head=head54.Tiled,tile=512):
    x=raw.npu()
    h=net.embed(x[None]).bfloat16()
    for layer in net.layers:
        h=Replay.apply(h,layer,layout,*layer.parameters()) if replay else layer(h,layout)
    h=norm(h[0,:-1],net.final)
    return head.apply(h,net.embed.weight.bfloat16(),x[1:],tile)

def vector(net):
    return torch.cat([p.grad.flatten() for p in net.parameters()])
def check(tr):
    net=build()
    raw=torch.from_numpy(tr[1024].astype(np.int64)).reshape(-1)
    layout=transfer(prepare(raw[None],"F",64,512,reuse_static=True),net)["F"]
    orig=torch.nn.functional.cross_entropy(net(raw[None],torch.arange(8191))[0][0],raw[1:].npu())
    orig.backward()
    base=vector(net)
    for kind,lay,remat in [('head',layout,False),('fused',Fused(8192,8192),False),('replay',Fused(8192,8192),True)]:
        net.zero_grad(set_to_none=True)
        z=objective(net,raw,lay,remat)
        z.backward()
        vec=vector(net)
        cosine=float(torch.nn.functional.cosine_similarity(vec,base,dim=0))
        rel=float((vec-base).norm()/base.norm())
        emit(check=kind,original=float(orig),loss=float(z),cosine=cosine,rel=rel)
        assert cosine>.999 and rel<.03 and abs(float(orig-z))<.001
    # A separate multi-tile check uses the original 512-query full mask.
    raw=torch.from_numpy(tr[1024:1026].reshape(-1).astype(np.int64))
    layout=transfer(prepare(raw[None],"F",64,512,reuse_static=True),net)["F"]
    net.zero_grad(set_to_none=True)
    a=objective(net,raw,layout,False)
    a.backward()
    base=vector(net)
    net.zero_grad(set_to_none=True)
    b=objective(net,raw,Fused(16384,8192),True)
    b.backward()
    vec=vector(net)
    cosine=float(torch.nn.functional.cosine_similarity(vec,base,dim=0))
    rel=float((vec-base).norm()/base.norm())
    emit(check='cross',original=float(a),loss=float(b),cosine=cosine,rel=rel)
    assert cosine>.999 and rel<.03 and abs(float(a-b))<.001
def test(tr,k,card):
    gc.collect()
    torch.npu.empty_cache()
    n=k*1024
    net=build()
    opt=optimizer(net)
    f=Fused(n,8192)
    replay=k>=512
    emit(start=k,card=card,tile=8192,replay=replay,wall=time.time())
    for i in range(4):
        start=1024+128*i
        raw=torch.from_numpy(tr[start:start+n//8192].reshape(-1).astype(np.int64))
        assert raw.numel()==n
        digest=hashlib.sha256(raw.numpy().tobytes()).hexdigest()
        for g in opt.param_groups:g['lr']=5e-6*(i+1)
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        t=time.perf_counter()
        opt.zero_grad(set_to_none=False)
        loss=objective(net,raw,f,replay)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        torch.npu.synchronize()
        sec=time.perf_counter()-t
        emit(step=i,n=n,secs=sec,peak=torch.npu.max_memory_allocated()/2**30,
             reserve=torch.npu.max_memory_reserved()/2**30,loss=float(loss),norm=float(grad),
             digest=digest,wall=time.time(),tile=8192,card=card,replay=replay)
        assert math.isfinite(float(loss)) and 0<float(grad)<1e5
        del loss,grad
if __name__=='__main__':
    card=int(sys.argv[1])
    setup(card)
    tr=corpus("../train")
    emit(sha=hashlib.sha256(ckpt.read_bytes()).hexdigest(),torch=torch.__version__,hw=torch.npu.get_device_name(card))
    for mode in sys.argv[2:]:
        if mode=="check":check(tr)
        else:test(tr,int(mode),card)
    emit(done=True)
