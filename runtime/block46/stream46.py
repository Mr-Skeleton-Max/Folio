"""U4 streaming decode. Same host index and cold-page protocol as Block45."""

from time import perf_counter
import torch
import numpy as np
from stack import linear, norm
from rotate44 import Position
from ops46 import Window, scale_table, joint, constants
from stream45 import Stream45


class Stream46(Stream45):
    @torch.no_grad()
    def __init__(self, m, tmp, windows=True, reader=True):
        super().__init__(m, tmp)
        self.windows = windows
        self.reader = reader
        self.params = constants(m)
        if windows:
            self.scales = scale_table(self.dev)
            self.cache[2:5] = [Window() for _ in range(3)]

    def local_layout(self, pos):
        if self.windows and len(pos.pos) == 1 and self.t >= 64:
            pos.factors46 = self.scales[self.t % 512]
            return pos
        return super().local_layout(pos)

    @torch.no_grad()
    def step(self, ids, decode=True):
        if not decode or self.t < 64 or not self.reader or self.t >= 2**32:
            return super().step(ids, decode)
        start = perf_counter()
        ids = torch.as_tensor(ids, dtype=torch.long).flatten()
        assert len(ids) == 1
        t = self.t
        pos = Position(torch.arange(t, t + 1), self.dev, 512)
        x, data = self.features(ids, pos)
        early = perf_counter()
        self.drain()
        job = self.pool.submit(self.index, data, True)
        local = self.local_layout(pos)
        for i in range(2, 5):
            self.cache[i].layout = local
            x = self.layers[i](x, self.cache[i])
        layer = self.layers[-1]
        q, k, v = linear(norm(x, layer.attn), layer.qkv).view(1, 1, 3, 4, 64).unbind(2)
        q = pos.rotate(norm(q, layer.q))
        k = pos.rotate(norm(k, layer.k))
        value = self.values.narrow(0, int(ids[0]), 1)
        row = torch.cat((k.flatten(), value.flatten(), v.flatten()[64:])).view(
            1, 1, 512
        )
        hot = torch.cat((self.hot, row), 1)
        self.hot = hot[:, 1:]
        host = row.view(torch.int16).cpu().numpy()
        ready = perf_counter()
        chosen, conf, (cold, anchors, confidence) = job.result()
        returned = perf_counter()
        self.store.append(host.tobytes())
        self.t += 1
        bank = torch.cat((hot, cold), 1)
        y, remote = joint(q, bank, anchors, confidence, self.params, t)
        z = self.model.combine(x, y, remote)
        torch.npu.synchronize()
        end = perf_counter()
        durations = (
            early - start,
            ready - early,
            returned - ready,
            end - returned,
            end - start,
            self.delivered - early,
            max(0.0, self.delivered - ready),
        )
        return z, chosen, conf, np.array(durations) * 1000
