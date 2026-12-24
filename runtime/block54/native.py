import torch, ctypes as C, time
from functools import lru_cache
from pathlib import Path
from optimized import CachedBus


@lru_cache(None)
def lib():
    f = C.CDLL(str(Path(__file__).with_name("libdma54.so"))).copy54
    f.argtypes = [C.POINTER(C.c_size_t), C.c_int, C.c_int]
    f.restype = C.c_int
    return f


def batch(copies, send):
    args = (C.c_size_t * (3 * len(copies)))()
    for i, (x, y, n) in enumerate(copies):
        args[3 * i] = x.data_ptr()
        args[3 * i + 1] = y.data_ptr()
        args[3 * i + 2] = n
    if lib()(args, len(copies), send):
        raise RuntimeError("NPU DMA submission failed")


class Native(CachedBus):
    def submit(self):
        if not self.todo:
            return
        start = time.perf_counter()
        self.send.wait_stream(self.stream)
        with torch.npu.stream(self.send):
            batch([(slot.host, a, slot.n) for a, slot in self.todo], 1)
            for a, slot in self.todo:
                a.record_stream(self.send)
        self.todo.clear()
        self.avail = 0
        self.subtime += time.perf_counter() - start

    def load(self, slot):
        h = slot.host
        with torch.npu.stream(self.recv):
            y = torch.empty(h.shape, dtype=h.dtype, device=slot.device)
            batch([(y, h, slot.n)], 0)
            slot.event = self.recv.record_event()
        slot.data = y
        self.loaded += slot.n
