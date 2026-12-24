"""Frozen final model, balanced paired stress panel, PG19 endpoints and concatenated histories."""
import sys, json, time
import numpy as np
from test61 import Path, sha, torch, root, sparse, metrics, emit
import common63, probe

common63.weight = Path("block64/long/step64.pt")
common63.digest = "2ead34eb8ca3fe87542bad1996e502e2394a17cab9d8e5dde89f30ebcfdf4f4f"
net=common63.load(sys.argv[1])
bg=np.memmap("../nightbooks.bin",mode="r",dtype="<u2")
start=time.time()
def panel(k, n):
    probe.lengths=[k]
    for i in range(n):
        # The first four backgrounds match the earlier protocol.
        # Other rows wrap a contiguous section of the same background bank.
        off=i*524288
        if off + (k-8)*1024 > len(bg):
            bank=np.resize(bg, off+(k-8)*1024)
        else:
            bank=bg
        for task in ("copy","many","update"):
            probe.fixed(net,bank,i,task)
        emit(finished=k,row=i,elapsed=time.time()-start)
def language():
    meta = json.loads((root / "books.json").read_text())
    raw=(root/"books.bin").read_bytes()
    assert sha(raw)==meta["sha"]
    books=np.frombuffer(raw,dtype="<u2")
    longest,=[r for r in meta["books"] if r["n"]==2**20]
    ids=(root/"long.bin").read_bytes()
    assert sha(ids)==(root/"long.sha256").read_text().strip()
    ids=np.frombuffer(ids,dtype="<u2")
    def score(x,**kw):
        assert len(x)==2**20+1
        for k in (8,128,1024):
            v=x[-k*1024-1:].astype(np.int64)
            y=torch.from_numpy(v[-1024:]).npu()
            z=sparse(net,torch.from_numpy(v[:-1].copy()),min(k*1024,16384))
            loss,hits=metrics(z,y)
            emit(k=k,loss=loss,hits=hits,target=sha(v[-1024:].data),input=sha(v.data),elapsed=time.time()-start,**kw)
    for offset in (-72,-48,-24,24,48,72):
        j=longest["start"]+offset*1024
        score(ids[j:j+2**20+1],book=longest["book"],shift=offset)
    # Multi-book histories. Match the last 128K of the target book exactly.
    for i,r in enumerate(b for b in meta["books"] if 131072<=b["n"]<2**20):
        pool=[b for b in meta["books"] if b["book"]!=r["book"] and b["n"]<2**20]
        np.random.default_rng(650991+i).shuffle(pool)
        pieces=[books[b["offset"]:b["offset"]+b["n"]] for b in pool]
        end=r["offset"]+r["n"]+1
        score(np.concatenate([np.concatenate(pieces)[:896*1024],books[end-131073:end]]),book=r["book"],packed=True)
for job in sys.argv[2:]:
    if job=="lm": language()
    else: panel(*map(int,job.split(",")))
    emit(completed=job,elapsed=time.time()-start)
emit(done=True)
