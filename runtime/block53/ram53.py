"""Single-backward activation swap. Dedicated DMA streams, reusable pinned slots."""

from contextlib import contextmanager
import torch


class Swap:
    def __init__(self, threshold=4, lookahead=2, mode="all"):
        self.send = torch.npu.Stream()
        self.recv = torch.npu.Stream()
        self.limit = threshold * 1024 * 1024
        self.depth = lookahead
        self.pool = []
        self.mode = mode
        self.begin()

    def begin(self):
        self.pending = []
        self.seen = {}
        self.total = self.downloaded = 0
        self.hits = 0

    def pack(self, x):
        n = x.numel() * x.element_size()
        if (
            x.device.type != "npu"
            or n < self.limit
            or not x.is_contiguous()
            or x.is_leaf
            and x.requires_grad
            or x.ndim < 3
        ):
            return x.detach()
        if self.mode.startswith("budget"):
            budget = int(self.mode[6:]) * 2**20
            if (
                self.total + n > budget
                or x.dtype != torch.bfloat16
                or x.shape[-1] not in (256, 704, 1408)
                or n < 4 * 2**20
            ):
                return x.detach()
        if self.mode == "early" and (
            x.shape[1] not in (8192, 512, 2048, 4096, 1024) or x.ndim > 4
        ):
            return x.detach()
        # Keep the recipe of repeated references only once. Never use a raw
        # device address as the sole key because the allocator recycles it.
        key = (id(x), x.data_ptr(), tuple(x.shape), x._version)
        import weakref

        prev = self.seen.get(key)
        if prev is not None and prev[0]() is x:
            return prev[1]
        i = len(self.pending)
        if i == len(self.pool):
            self.pool.append(None)
        h = self.pool[i]
        if h is None or h.shape != x.shape or h.dtype != x.dtype:
            h = torch.empty(x.shape, dtype=x.dtype, device="cpu", pin_memory=True)
            assert h.is_pinned()
            self.pool[i] = h
        self.send.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.send):
            h.copy_(x.detach(), non_blocking=True)
            x.record_stream(self.send)
            done = self.send.record_event()
        self.pending.append([x.device, done, None, None, False])
        self.seen[key] = (weakref.ref(x), i)
        self.total += n
        return i

    def fetch(self, i):
        device, ready, dev, event, used = self.pending[i]
        if dev is not None:
            return
        host = self.pool[i]
        with torch.npu.stream(self.recv):
            self.recv.wait_event(ready)
            dev = host.to(device, non_blocking=True)
            event = self.recv.record_event()
        self.downloaded += dev.numel() * dev.element_size()
        self.pending[i] = [device, ready, dev, event, used]

    def unpack(self, i):
        if torch.is_tensor(i):
            return i
        if self.pending[i][2] is not None:
            self.hits += 1
        self.fetch(i)
        entry = self.pending[i]
        out = entry[2]
        stream = torch.npu.current_stream()
        stream.wait_event(entry[3])
        out.record_stream(stream)
        entry[2] = None
        entry[4] = True
        for j in range(i - 1, max(-1, i - 1 - self.depth), -1):
            if not self.pending[j][4]:
                self.fetch(j)
        return out

    @contextmanager
    def save(self):
        self.begin()
        with torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack):
            yield
