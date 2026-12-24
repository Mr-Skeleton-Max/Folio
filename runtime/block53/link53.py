"""Defer the physical KV write until after the output has started computing."""

from time import perf_counter
import torch
import numpy as np
from stack import linear, norm
from rotate44 import Position
from ops46 import joint
from stream47 import Stream47


class Linked(Stream47):
    pipelined = False

    def commit_row(self, ready):
        ready.synchronize()
        self.store.append(self.host_row.numpy().tobytes())

    @torch.no_grad()
    def step(self, ids, decode=True):
        if (
            not self.pipelined
            or not decode
            or self.t < 64
            or not self.reader
            or self.t >= 2**32
        ):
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
        x = self.stack(x, local)
        layer = self.layers[-1]
        if hasattr(self, "last"):
            q, k, v = self.last.project(x)
            q, k = pos.rotate(q), pos.rotate(k)
        else:
            q, k, v = (
                linear(norm(x, layer.attn), layer.qkv).view(1, 1, 3, 4, 64).unbind(2)
            )
            q = pos.rotate(norm(q, layer.q))
            k = pos.rotate(norm(k, layer.k))
        value = self.values.narrow(0, int(ids[0]), 1)
        row = torch.cat((k.flatten(), value.flatten(), v.flatten()[64:])).view(
            1, 1, 512
        )
        hot = torch.cat((self.hot, row), 1)
        self.hot = hot[:, 1:]
        if not hasattr(self, "host_row"):
            self.host_row = torch.empty(512, dtype=torch.int16, pin_memory=True)
        self.host_row.copy_(row.view(torch.int16).flatten(), non_blocking=True)
        event = torch.npu.current_stream().record_event()
        ready = perf_counter()
        chosen, conf, (cold, anchors, confidence) = job.result()
        returned = perf_counter()
        self._edge = self.pool.submit(self.commit_row, event)
        self.t += 1
        bank = torch.cat((hot, cold), 1)
        y, remote = joint(q, bank, anchors, confidence, self.params, t)
        z = (
            self.last.combine(x, y, remote)
            if hasattr(self, "last")
            else self.model.combine(x, y, remote)
        )
        # The upper block consumes this output on the same stream.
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
