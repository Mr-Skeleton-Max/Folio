"""Single-stream whole-model benchmark. Same real input through every speed point."""
import os,fcntl,json,time,tempfile,sys
from pathlib import Path
import numpy as np
from test61 import Full,ResidualStack,sha,torch,emit,setup
from engine53 import disk_engine
from time import perf_counter as now

def model(arm):
    if arm=="folio":
        path=Path("block64/long/step64.pt")
        expect="2ead34eb8ca3fe87542bad1996e502e2394a17cab9d8e5dde89f30ebcfdf4f4f"
        net=ResidualStack("identity",3501)
    else:
        path=Path("block60/exp1/full12/lm-40960.pt")
        expect="bd8295875ed6ebade2c179660de28e291f01c676588915f782d9f15a79577849"
        net=Full(12,3501)
    assert sha(path.read_bytes())==expect
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    net.explore=0
    emit(arm=arm,sha=expect,params=sum(v.numel() for v in net.parameters()))
    return net.eval().requires_grad_(False).npu()

device = os.environ.get("FOLIO_DEVICE", "sda")
def counter():
    return list(map(int,Path(f"/sys/block/{device}/stat").read_text().split()))
def io(e):
    a=[0]*4
    if hasattr(e,"a"):
        a=[sum(x.store.io[k] for x in [e.a,e.b]) for k in ("index_read","kv_read","index_write","kv_write")]
    return np.array(a)
def flush(e):
    if hasattr(e,"a"):
        for x in (e.a,e.b):
            x.drain()
            assert x.store.nkv==e.t and x.store.nkeys==e.t-66
    torch.npu.synchronize()
def data():
    md=json.loads(Path("block61/books.json").read_text())
    buf=Path("block61/books.bin").read_bytes()
    assert sha(buf)==md["sha"]
    row,=[r for r in md["books"] if r["n"]==1048576]
    ids=np.frombuffer(buf,dtype="<u2")[row["offset"]:row["offset"]+1048577]
    assert sha(ids.data)==row["sha"]
    return ids.astype(np.int64)
def open_engine(net,arm,tmp):
    if arm=="folio":
        e=disk_engine(net,tmp)
        assert all(fcntl.fcntl(f,fcntl.F_GETFL)&os.O_DIRECT for x in (e.a,e.b) for f in x.store.fd)
        return e
    from dense65 import Engine
    return Engine(net)
@torch.no_grad()
def run(card,arm,mode,maxk):
    setup(int(card))
    x=data()
    net=model(arm)
    emit(storage=counter(),array=Path(f"/sys/block/{device}/device/model").read_text().strip(),rotational=Path(f"/sys/block/{device}/queue/rotational").read_text().strip())
    for warm in (True,False):
        with tempfile.TemporaryDirectory(dir=os.environ.get("FOLIO_SSD", "/tmp")) as tmp:
            e=open_engine(net,arm,tmp)
            try:
                if warm:
                    e.prefill(x[:1024])
                    for v in x[1024:1088]: e.step([int(v)])[0].argmax(-1).item()
                    flush(e)
                    emit(warm=True)
                    continue
                for k in (8,16,32,64,128,256,512,1024):
                    if k>int(maxk): break
                    end=k*1024
                    b=e.t
                    startio=io(e)
                    sectors=counter()
                    torch.npu.reset_peak_memory_stats()
                    start=now()
                    stop=end-(2048 if mode=="free" else 256)
                    while e.t<stop:
                        e.prefill(x[e.t:min(e.t+8192,stop)])
                        if e.t%65536==0: emit(progress=e.t,sec=now()-start)
                    flush(e)
                    pre=now()-start
                    preio=io(e)
                    latency=[]
                    scores=[]
                    answers=[]
                    if mode=="free":
                        rng=np.random.default_rng(77165+k)
                        # Source bands lie outside all earlier modified query bands.
                        offsets=rng.permutation(16)
                        for j in range(16):
                            p=end//4+int(offsets[j])*104
                            w=[6,10,14,20][j%4]
                            size=[8,16,32,64][j//4]
                            g=e.t
                            e.prefill(x[g:g+128-w-size])
                            e.prefill(x[p:p+w-1])
                            tok=int(x[p+w-1])
                            out=[]
                            for step in range(size):
                                tok=int(e.step([tok])[0].argmax(-1).item())
                                out.append(tok)
                            e.step([tok])
                            gold=x[p+w:p+w+size]
                            assert e.t==g+128
                            answers.append(dict(src=p,w=w,n=size,first=int(out[0]==gold[0]),right=int((out==gold).sum()),exact=int(np.array_equal(out,gold)),pred=out,gold=gold.tolist()))
                        flush(e)
                        emit(free=k,exact=sum(a["exact"] for a in answers),total=len(answers),rows=answers)
                        continue
                    tick=now()
                    for v in x[stop:end]:
                        u=now()
                        y=e.step([int(v)])[0]
                        y.argmax(-1).item()
                        latency.append(now()-u)
                        scores.append(y.view(-1).clone())
                    flush(e)
                    elapsed=now()-tick
                    peak=torch.npu.max_memory_allocated()/2**20
                    assert e.t==end
                    target=torch.from_numpy(x[stop+1:end+1]).npu()
                    z=torch.stack(scores).float()
                    ce=float(torch.nn.functional.cross_entropy(z,target))
                    assert np.isfinite(ce)
                    emit(k=k,b=b,pre=pre,decode=elapsed,pre_n=stop-b,n=end-stop,
                         pre_rate=(stop-b)/pre,rate=(end-stop)/elapsed,p95=float(np.percentile(latency,95)*1000),peak=peak,
                         ce=ce,hits=int((z.argmax(-1)==target).sum()),prefill_io=(preio-startio).tolist(),decode_io=(io(e)-preio).tolist(),
                         sectors=(np.array(counter())-sectors).tolist(),digest=sha(x[:end+1].data))
                    del z,y,scores
            finally: e.close()
            del e
    emit(done=arm,mode=mode)
if __name__=="__main__": run(*sys.argv[1:])
