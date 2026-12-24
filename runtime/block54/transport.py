"""One forward, two independent DMA streams. Page saved storage, preserving tensor views."""

from contextlib import nullcontext
import numpy as np
import torch
from audit53 import ResidentTape
from ooc53 import segment


class Slot:
    def __init__(self, host, device, dtype):
        self.host = host
        self.device = device
        self.dtype = dtype
        self.n = host.numel() * host.element_size()
        self.reqs = 0
        self.data = None
        self.event = None


class Traffic:
    def __init__(self, look=512, limit=512, flush=100):
        self.look = look * 2**20
        self.limit = limit * 1024
        self.flush = flush * 2**20
        self.stream = torch.npu.current_stream()
        self.send = torch.npu.Stream()
        self.recv = torch.npu.Stream()
        self.todo = []
        self.avail = 0
        self.sizes = 0
        self.refs = {}
        self.book = []
        self.orders = []
        self.hits = 0
        self.misses = 0
        self.loaded = 0
        self.track = []

    def pack(self, x):
        if (
            x.device.type != "npu"
            or x.numel() * x.element_size() < self.limit
            or x.is_leaf
            and x.requires_grad
        ):
            return x.detach()
        st = x.untyped_storage()
        key = (st._cdata, x.dtype, x._version)
        if key not in self.refs:
            # Hold a weak storage reference so the pointer cannot be reused.
            self.book.append(st._weak_ref())
            a = x.detach().as_strided((st.nbytes() // x.element_size(),), (1,), 0)
            h = torch.empty(a.shape, dtype=a.dtype, pin_memory=True)
            slot = Slot(h, x.device, x.dtype)
            self.refs[key] = slot
            self.todo.append((a, slot))
            self.sizes += slot.n
            self.avail += slot.n
            self.orders.append(slot)
            if self.avail >= self.flush:
                self.submit()
        item = self.refs[key]
        item.reqs += 1
        return item, tuple(x.shape), x.stride(), x.storage_offset()

    def submit(self):
        if self.todo:
            self.send.wait_stream(self.stream)
            with torch.npu.stream(self.send):
                for a, slot in self.todo:
                    slot.host.copy_(a, non_blocking=True)
                    a.record_stream(self.send)
            self.todo.clear()
            self.avail = 0

    def begin(self):
        self.submit()
        for p in self.book:
            torch.UntypedStorage._free_weak_ref(p)
        self.book.clear()
        self.refs.clear()
        self.recv.wait_stream(self.send)
        self.queue = list(reversed(self.orders))
        self.i = 0

    def load(self, slot):
        # Allocate on the copy stream to avoid racing compute-stream reuse.
        h = slot.host
        with torch.npu.stream(self.recv):
            y = torch.empty(h.shape, dtype=h.dtype, device=slot.device)
            y.copy_(h, non_blocking=True)
            slot.event = self.recv.record_event()
        slot.data = y
        self.loaded += slot.n

    def unpack(self, r):
        if torch.is_tensor(r):
            return r
        slot, size, stride, off = r
        if slot.data is None:
            self.misses += 1
            self.load(slot)
        else:
            self.hits += 1
        self.stream.wait_event(slot.event)
        slot.data.record_stream(self.stream)
        view = slot.data.as_strided(size, stride, off)
        slot.reqs -= 1
        if not slot.reqs:
            self.loaded -= slot.n
            slot.data = None
        self.fill()
        return view

    def fill(self):
        while self.i < len(self.queue) and self.loaded < self.look:
            slot = self.queue[self.i]
            self.i += 1
            if slot.data is None and slot.reqs:
                self.load(slot)

    def finish(self):
        self.stream.wait_stream(self.recv)
        self.stream.wait_stream(self.send)


def once(net, x, c, look=512, limit=512, flush=100, last=False):
    tape = ResidentTape(x, c, False)
    tape.offsets = np.full(len(x), -1, np.int32)
    traffic = Traffic(look, limit, flush)
    loss = 0.0
    for s in range(0, len(x), c):
        spill = s + c < len(x) or last
        with (
            torch.autograd.graph.saved_tensors_hooks(traffic.pack, traffic.unpack)
            if spill
            else nullcontext()
        ):
            z, a = segment(tape, net, s, False, False)
        loss = loss + z * a
        traffic.submit()
    traffic.begin()
    traffic.fill()
    loss.backward()
    traffic.finish()
    tape.stats = dict(
        mib=traffic.sizes / 2**20,
        slots=len(traffic.orders),
        hits=traffic.hits,
        misses=traffic.misses,
    )
    return float(loss), tape
