"""Four-bit bounded routing hints. All full records and all historical KV are on SSD."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
import torch
from fusion35 import launch
import engine71

CAP = 1048576
RING = CAP + 512


@lru_cache(None)
def kernels():
    so = C.CDLL(str(Path(__file__).with_name("libcoarse71.so")))
    ref = engine71.ops()[0]
    pair = (so.aclrtlaunch_pack71, so.aclrtlaunch_filter71)
    for f in pair:
        f.argtypes, f.restype = ref.argtypes, ref.restype
    return pair


def gate(cache, weight, x, ids, t, budget):
    assert 4 <= budget <= 16
    args = torch.cat((weight, x.flatten(), ids.flatten()))
    out = torch.empty_like(ids)
    launch(kernels()[1], cache, args, out, len(x), (t << 5) | budget)
    return out


class HintDirectory(engine71.Directory):
    def __init__(self, u, budget):
        super().__init__(u)
        self.hints = torch.zeros((RING, 32), dtype=torch.float32, device=u.dev)
        self.pack = kernels()[0]
        self.budget = budget

    def route(self, t, x, query):
        if not query:
            super().route(t, x, False)
            launch(self.pack, self.pending, self.pending, self.hints, len(x), t)
            return
        return super().route(t, x, True)

    def shortlist(self, x, slots):
        launch(self.pack, self.pending, self.pending, self.hints, len(x), self.t)
        return gate(self.hints, self.weight, x, slots, self.t, self.budget)


def disk_engine(model, folder, budget=8):
    class Capped(HintDirectory):
        def __init__(self, u):
            super().__init__(u, budget)

    return engine71.disk_engine(model, folder, directory=Capped)


if __name__ == "__main__":
    import measure71, sys
    from functools import partial

    measure71.bench(partial(disk_engine, budget=int(sys.argv[1])), int(sys.argv[2]))
