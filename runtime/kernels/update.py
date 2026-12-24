"""Single-sequence resident training. Capture the CUDA step once, including AdamW."""

import torch
from torch.nn import functional as F

from .training import layout


class Trainer:
    def __init__(self, model, lr=1e-5, graph=True, original=False):
        if not model.native or model.lower.unit.device.type not in ("cuda", "mps"):
            raise ValueError("Trainer requires a native CUDA or MPS model")
        self.net = model.train()
        self.cuda = model.lower.unit.is_cuda
        self.capture = graph and self.cuda and not original
        self.net.fast_train = not original
        options = (
            {"fused": True, "capturable": self.capture}
            if self.cuda and not original
            else {"foreach": False}
        )
        self.opt = torch.optim.AdamW(
            model.parameters(), lr=lr, betas=(0.9, 0.95), **options
        )
        self.graph = None
        self.warm = 0
        self.replays = 0

    def _update(self, batch, plan=None):
        x, q, y = batch
        self.opt.zero_grad(set_to_none=True)
        if self.net.fast_train:
            loss = self.net.loss(x, q, y, plan)
        else:
            loss = F.cross_entropy(self.net(x, q)[0][0], y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), 1.0, foreach=self.cuda and self.net.fast_train
        )
        self.opt.step()
        return torch.stack((loss.detach(), norm))

    def step(self, batch):
        x, q, y = batch
        if (
            x.ndim != 2
            or x.size(0) != 1
            or x.size(1) < 2
            or q.ndim != 1
            or not len(q)
            or q.shape != y.shape
        ):
            raise ValueError("expected one sequence with one target per query")
        if not all(
            t.device == self.net.lower.unit.device and t.dtype == torch.long
            for t in batch
        ):
            raise ValueError("use int64 tensors on the model device")
        if not self.capture or x.size(1) % 64 or x.size(1) > 8192:
            return self._update(batch)
        with torch.cuda.device(x.device):
            return self._graph_step(batch)

    def _graph_step(self, batch):
        x = batch[0]
        # The live count is data dependent. Build the map afresh, rounding UP
        # to a reusable width. Wider batches use eager execution without eviction.
        if self.warm < 2:
            self.warm += 1
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                result = self._update(batch)
            stream.synchronize()
            return result
        if self.graph is None:
            self.fixed = tuple(a.clone() for a in batch)
            self.plan = layout(x[0], min(x.size(1), 3072))
            self.graph = torch.cuda.CUDAGraph()
            self.captured_lr = self.opt.param_groups[0]["lr"]
            with torch.cuda.graph(self.graph):
                self.metrics = self._update(self.fixed, self.plan)
        else:
            if self.opt.param_groups[0]["lr"] != self.captured_lr or any(
                a.shape != b.shape for a, b in zip(batch, self.fixed)
            ):
                return self._update(batch)
            limit = self.plan["ledger_tiles"].count
            plan = layout(x[0], limit)
            if plan["ledger_tiles"].count != limit:
                return self._update(batch, plan)
            for a, b in zip(self.fixed, batch):
                a.copy_(b)
            for a, b in zip(self.plan["group"], plan["group"]):
                a.copy_(b)
            # The window, query scale factors for position and tile origins
            # are shape-only constants. The Ledger keys, expiry and live scales vary.
            a, b = self.plan["ledger_tiles"], plan["ledger_tiles"]
            a.keys.copy_(b.keys)
            a.mask.copy_(b.mask)
            a.right.copy_(b.right)
            if a.scale is not None:
                a.scale.copy_(b.scale)
        self.graph.replay()
        self.replays += 1
        return self.metrics.clone()
