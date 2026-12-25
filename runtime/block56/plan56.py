"""Prepare only immutable historical rows one tile ahead of reverse traversal."""

from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import torch
from host53 import compact
from rows56 import rows


class Prefetch:
    def __init__(self, *args):
        super().__init__(*args)
        self.reads = {}
        self.prepare = ThreadPoolExecutor(max_workers=1)
        self.stream = torch.npu.Stream()
        self.prefetched = 0
        self.stall = 0.0
        self.next = None
        self.ready = {}
        self.windows = {}
        self.checkpoint_bytes = 0
        self.scratch = np.full(self.length, -1, np.int32)

    def checkpoint(self, x):
        return self.host_checkpoint(x)[0]

    def host_checkpoint(self, *values):
        buffers = [torch.empty(x.shape, dtype=x.dtype, pin_memory=True) for x in values]
        if self.s and getattr(self, "direct_codes", False):
            # Use one FIFO for both the write and the later prefetch. The
            # source may die on the compute stream before DMA completes.
            self.stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self.stream):
                for buf, x in zip(buffers, values):
                    buf.copy_(x, non_blocking=True)
                    x.record_stream(self.stream)
        else:
            for buf, x in zip(buffers, values):
                buf.copy_(x, non_blocking=True)
        size = sum(x.nbytes for x in buffers)
        self.sent += size
        self.checkpoint_bytes += size
        return buffers

    def activations(self, s):
        if not self.keep_replay:
            yield self.bridges[s]
            yield self.saved_attention[s, 0]
            yield self.saved_attention[s, 1]
        if self.windows:
            for block in range(2):
                for layer in range(2, 5):
                    yield self.windows[s, block, layer]

    def stage(self, s):
        # No access to the mutable gradient banks. Upper addresses were
        # recorded in the forward pass but not yet compacted.
        torch.npu.set_device(self.tau.device)
        work = self.reads.pop(s, {})
        if getattr(self, "direct_codes", False):
            local, old = None, ()
        else:
            local, old = compact(self.data[1, s], self.scratch, s, self.n)
        if len(old) and (1, "code") in self.states:
            work[1, "code"] = old
        result = {}
        with torch.npu.stream(self.stream), torch.no_grad():
            for k, index in work.items():
                bank = self.states[k][0]
                buf = torch.empty(
                    (len(index), bank.shape[1]), dtype=bank.dtype, pin_memory=True
                )
                rows(bank, torch.from_numpy(index), buf, self.workers)
                y = buf.to(self.tau.device, non_blocking=True)
                result[k] = (index, y)
            if getattr(self, "direct_codes", False):
                # Only this tile's immutable checkpoints are prefetched.
                for tensors in self.activations(s):
                    for i, x in enumerate(tensors):
                        tensors[i] = x.to(self.tau.device, non_blocking=True)
            event = self.stream.record_event()
        return s, result, (local, old), event

    def begin(self, s, reverse):
        super().begin(s, reverse)
        if reverse and s:
            t = time.perf_counter()
            tag, self.ready, blob, evt = self.next.result()
            if blob[0] is not None:
                self.blobs[1, s] = blob
            assert tag == s
            self.next = None
            torch.npu.current_stream().wait_event(evt)
            if getattr(self, "direct_codes", False):
                for tensors in self.activations(s):
                    for x in tensors:
                        x.record_stream(torch.npu.current_stream())
                        self.received += x.nbytes
                        self.prefetched += x.nbytes
            self.stall += time.perf_counter() - t

    def get(self, key, indices=None):
        if indices is None or self.s >= self.cut:
            return super().get(key, indices)
        tag = self.block, key
        sel = self.map[indices] if key in ("state", 1) else indices
        if not self.reverse:
            self.reads.setdefault(self.s, {})[tag] = sel.copy()
        elif tag in self.ready:
            old, y = self.ready.pop(tag)
            if not np.array_equal(old, sel):
                raise RuntimeError("replay address drift")
            y.record_stream(torch.npu.current_stream())
            size = y.numel() * y.element_size()
            self.prefetched += size
            self.received += size
            if key == "code":
                y = y.float() / 256
            y.requires_grad_(True)
            self.inputs.append((y, self.states[tag][1], torch.from_numpy(old), key))
            return y
        return super().get(key, indices)

    def back(self, loss, scale):
        if self.ready:
            raise RuntimeError("unconsumed historical rows")
        s = min(self.s, self.cut) - self.n
        if s > 0:
            self.next = self.prepare.submit(self.stage, s)
        super().back(loss, scale)
        if self.s == 0:
            self.prepare.shutdown()
            assert not self.windows
            self.stats.update(
                prefetch_gib=self.prefetched / 2**30, stage_wait=self.stall
            )
