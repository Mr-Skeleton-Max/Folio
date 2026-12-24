"""Submit the next prefetch at a low-water mark and wait once per copy group."""

from pages55 import Pages
import torch
from native import batch
from types import SimpleNamespace


class Burst(Pages):
    def fill(self):
        if self.i == len(self.pages) or self.loaded > self.look * 3 // 4:
            return
        with torch.npu.stream(self.recv):
            todo = []
            event = SimpleNamespace(waited=False)
            while self.i < len(self.pages) and self.loaded < self.look:
                h, n, slots = self.pages[self.i]
                self.i += 1
                required = [r for r in slots if r.data is None and r.reqs]
                if not required:
                    continue
                buf = torch.empty(n, dtype=torch.uint8, device=required[0].device)
                todo.append((buf, h, n))
                page = SimpleNamespace(recorded=False, event=event)
                ptr = h.data_ptr()
                for r in required:
                    offset = r.host.data_ptr() - ptr
                    r.page = page
                    r.data = buf[offset : offset + r.n].view(r.host.dtype)
                    self.loaded += r.n
            if todo:
                batch(todo, 0)
                event.ticket = self.recv.record_event()

    def unpack(self, r):
        if torch.is_tensor(r):
            return r
        if isinstance(r[0], str) or r[0].data is None:
            return super().unpack(r)
        slot, size, stride, off = r
        if not getattr(slot, "used", False):
            self.actual.append(slot.number)
            slot.used = True
        if not hasattr(slot, "page"):
            return super().unpack(r)
        self.hits += 1
        p = slot.page
        if not p.event.waited:
            self.stream.wait_event(p.event.ticket)
            p.event.waited = True
        if not p.recorded:
            slot.data.record_stream(self.stream)
            p.recorded = True
        view = slot.data.as_strided(size, stride, slot.data.storage_offset() + off)
        slot.reqs -= 1
        if not slot.reqs:
            self.loaded -= slot.n
            slot.data = None
            self.fill()
        return view
