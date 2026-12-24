"""U4 SSD inference. Keep chronological prefix scans and choose a prefill scorer per stream."""

from scan69 import disk_engine as host
from device69 import Rerank


def disk_engine(model, folder, *, scorer="cpu"):
    if scorer not in ("cpu", "npu"):
        raise ValueError("scorer must be cpu or npu")
    e = host(model, folder)
    if scorer == "npu":
        try:
            e.a.rerank = Rerank(e.a.store, e.a.dev)
        except Exception:
            e.close()
            raise
    return e
