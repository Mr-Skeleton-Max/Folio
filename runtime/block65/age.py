"""Diagnostic only. Intervene on the frozen readers for the seven natural 1M suffixes."""
import sys,json
import numpy as np
from test61 import Path, sha, torch, root, sparse, metrics, emit
import common63
from diagnose import change

common63.weight=Path("block64/long/step64.pt")
common63.digest="2ead34eb8ca3fe87542bad1996e502e2394a17cab9d8e5dde89f30ebcfdf4f4f"
net=common63.load(sys.argv[1])
meta=json.loads((root/"books.json").read_text())
book,=[r for r in meta["books"] if r["n"]==2**20]
raw=(root/"long.bin").read_bytes()
assert sha(raw)==(root/"long.sha256").read_text().strip()
ids=np.frombuffer(raw,dtype="<u2")
import overlap
original=overlap.contiguous_read
for limit in (131072,8192):
    def bounded(m,bank,chosen,conf,mode,tape):
        q=bank[-1]
        positions=m.positions(q,chosen,mode)[:,:,65:]
        tape.remap=tape.remap.masked_fill(positions<q[None,:,None]-limit,-1)
        return original(m,bank,chosen,conf,mode,tape)
    overlap.contiguous_read=bounded
    try:
        mode="keep"+str(limit)
        for offset in range(-72,73,24):
            j=book["start"]+offset*1024
            x=ids[j:j+2**20+1].astype(np.int64)
            z=sparse(net,torch.from_numpy(x[:-1].copy()),16384)
            loss,hits=metrics(z,torch.from_numpy(x[-1024:]).npu())
            emit(mode=mode,book=book["book"],shift=offset,target=sha(x[-1024:].data),loss=loss,hits=hits)
    finally:
        overlap.contiguous_read=original
emit(done=True)
