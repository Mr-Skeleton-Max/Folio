"""Pack consecutive activations into DMA pages. Views use absolute storage offsets."""

import torch
from native import batch
from mask55 import MaskStage


class Pages(MaskStage):
    pack_out = False
    width = 96

    def __init__(self, *args):
        super().__init__(*args)
        self.pages = []
        self.page_count = 0

    def submit(self):
        if not self.todo:
            return
        base = begin = None
        groups = []
        for a, r in self.todo:
            h = r.host
            s = h.untyped_storage().data_ptr()
            if (
                not groups
                or s != base
                or h.data_ptr() + r.n - begin > self.width * 2**20
            ):
                base = s
                begin = h.data_ptr()
                groups.append([])
            groups[-1].append((a, r))
        self.send.wait_stream(self.stream)
        with torch.npu.stream(self.send):
            out = []
            for group in groups:
                slots = [r for a, r in group]
                h = slots[0].host
                span = slots[-1].host.data_ptr() + slots[-1].n - h.data_ptr()
                self.pages.append((h, span, slots))
                if self.pack_out and len(group) > 1 and span == sum(r.n for r in slots):
                    z = torch.cat([a.view(torch.uint8) for a, r in group])
                    out.append((h, z, span))
                else:
                    out.extend((r.host, a, r.n) for a, r in group)
                for a, r in group:
                    a.record_stream(self.send)
            batch(out, 1)
        self.todo.clear()
        self.avail = 0

    def begin(self):
        super().begin()
        order = {id(r): i for i, r in enumerate(self.queue)}
        self.pages.sort(key=lambda item: min(order[id(r)] for r in item[2]))
        self.page_count = len(self.pages)

    def fill(self):
        if self.i == len(self.pages) or self.loaded >= self.look:
            return
        with torch.npu.stream(self.recv):
            todo = []
            ready = []
            while self.i < len(self.pages) and self.loaded < self.look:
                h, span, group = self.pages[self.i]
                self.i += 1
                waiting = [r for r in group if r.data is None and r.reqs]
                if not waiting:
                    continue
                buf = torch.empty(span, dtype=torch.uint8, device=waiting[0].device)
                todo.append((buf, h, span))
                for r in waiting:
                    offset = r.host.data_ptr() - h.data_ptr()
                    r.data = buf[offset : offset + r.n].view(r.host.dtype)
                    self.loaded += r.n
                    ready.append(r)
            if todo:
                batch(todo, 0)
                e = self.recv.record_event()
                for r in ready:
                    r.event = e

    def unpack(self, r):
        if torch.is_tensor(r) or isinstance(r[0], str):
            return super().unpack(r)
        slot, size, stride, off = r
        if not getattr(slot, "used", False):
            self.actual.append(slot.number)
            slot.used = True
        if slot.data is None:
            self.misses += 1
            self.load(slot)
        else:
            self.hits += 1
        self.stream.wait_event(slot.event)
        slot.data.record_stream(self.stream)
        view = slot.data.as_strided(size, stride, slot.data.storage_offset() + off)
        slot.reqs -= 1
        if not slot.reqs:
            self.loaded -= slot.n
            slot.data = None
        self.fill()
        return view
