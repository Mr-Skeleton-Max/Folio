import torch, numpy as np
from torch.nn import functional as F
from scan69 import kernel, scan, schedule


class HalfScan:
    def __init__(self, stream):
        self.inner = stream.model
        kernel()

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def streaming(self, ids, hist, state):
        if len(ids) == 1:
            return self.inner.streaming(ids, hist, state)
        layer = self.inner.net.layers[0]
        n = len(ids)
        assert n <= 512 and hist.dtype == torch.float32 and hist.shape == (1, n, 96)
        order = np.argsort(ids.numpy(), kind="stable")
        tokens = ids.numpy()[order]
        starts = np.r_[0, 1 + np.flatnonzero(tokens[1:] != tokens[:-1])]
        sizes = np.diff(np.r_[starts, n])
        prev = np.arange(n) - 1
        prev[starts] = n + starts
        meta = np.stack([order, order.argsort(), tokens, prev]).astype(np.int64)
        order, undo, tokens, prev = torch.from_numpy(meta).to(hist.device).unbind()
        last = torch.from_numpy(starts + sizes - 1).to(hist.device)
        idx = tokens.index_select(0, last)
        v = hist.view(n, 96).index_select(0, order)

        def update(i, r):
            b = state[i].index_select(0, tokens).float()
            tail = scan(
                schedule(starts, sizes, n, b.shape[1]), 1 - r, r * v[:, None], b
            )
            before = torch.cat((tail, b)).index_select(0, prev)
            state[i].index_copy_(0, idx, tail.index_select(0, last).half())
            return before

        matrix = update(0, layer.rate())
        trace = update(1, layer.write(v, matrix))
        return F.normalize(
            trace[:, 0].index_select(0, undo).view_as(hist), dim=-1, eps=1e-5
        )
