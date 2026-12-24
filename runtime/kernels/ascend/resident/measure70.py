"""Timed stream with an index occupancy census only after the last measurement."""

import numpy as np
import torch
import measure69, engine70, serve, prefill66

close = prefill66.Stream66.close


def finish(self):
    try:
        if self.t == 1048576:
            for name, u in (("lower", self.a), ("upper", self.b)):
                assert u.directory.t == self.t and not u.queue
                assert u.store.io["index_read"] == u.store.io["index_write"] == 0
                pages = u.directory.table[: 2**28].view(torch.int32).view(-1, 64)
                ids = pages[:, 0].contiguous().cpu().numpy()
                assert 0 <= ids.min() and ids.max() <= self.t - 66
                live = ids[ids > 0]
                unique = np.unique(live)
                counts = (ids.reshape(-1, 16) > 0).sum(1)
                serve.emit(
                    census=name,
                    rows=len(ids),
                    live=len(live),
                    distinct=len(unique),
                    pages=len(counts),
                    empty=int((counts == 0).sum()),
                    full=int((counts == 16).sum()),
                    histogram=np.bincount(counts, minlength=17).tolist(),
                    local=int(np.count_nonzero(ids[: 3 * 81920 * 16])),
                )
    finally:
        close(self)


if __name__ == "__main__":
    prefill66.Stream66.prefill = measure69.measured
    prefill66.Stream66.close = finish
    serve.disk_engine = engine70.disk_engine
    serve.run(0, "folio", "speed", 1024)
