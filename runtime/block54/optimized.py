from improve import Host
from ooc53 import train_stream
from advanced import Bus
import advanced
from transport import Slot
import torch
import time


class Arena:
    def __init__(self):
        self.pool = []
        self.reset()

    def reset(self):
        self.a = self.offset = 0

    def take(self, x):
        n = x.numel() * x.element_size()
        if n > 512 * 2**20:
            return torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
        if self.offset + n > 512 * 2**20:
            self.a += 1
            self.offset = 0
        while self.a >= len(self.pool):
            self.pool.append(
                torch.empty(512 * 2**20, dtype=torch.uint8, pin_memory=True)
            )
        y = self.pool[self.a][self.offset : self.offset + n].view(x.dtype)
        self.offset += (n + 511) // 512 * 512
        return y


pool = Arena()
streams = None


class CachedBus(Bus):
    def __init__(self, *args):
        global streams
        super().__init__(*args)
        if streams is None:
            streams = (self.send, self.recv)
        self.send, self.recv = streams
        self.memtime = 0.0
        self.subtime = 0.0
        self.packtime = 0.0
        self.down = 0.0
        self.time0 = time.perf_counter()
        pool.reset()

    def pack(self, x):
        if self.recipe and x.data_ptr() in self.recipe:
            which, args = self.recipe[x.data_ptr()]
            self.extra += x.numel() * x.element_size()
            return ("kv", which, tuple(self.stash(v) for v in args))
        if self.tail is not None and self.sizes - self.tail >= self.suffix * 2**20:
            return x.detach()
        return self.stash(x)

    def stash(self, x):
        start = time.perf_counter()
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
            self.book.append(st._weak_ref())
            a = x.detach().as_strided((st.nbytes() // x.element_size(),), (1,), 0)
            m = time.perf_counter()
            h = pool.take(a)
            self.memtime += time.perf_counter() - m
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
        self.packtime += time.perf_counter() - start
        return item, tuple(x.shape), x.stride(), x.storage_offset()

    def submit(self):
        m = time.perf_counter()
        super().submit()
        self.subtime += time.perf_counter() - m

    def finish(self):
        super().finish()
        self.profile = dict(mem=self.memtime, sub=self.subtime, pack=self.packtime)
        from replay import log

        log(**self.profile)


def train(net, x, c, mode):
    if mode == "ram2":
        return train_stream(net, x, c, False, Host)
    old = advanced.Bus
    if mode.startswith("rn"):
        from native import Native

        advanced.Bus = Native
    else:
        advanced.Bus = CachedBus
    try:
        return advanced.test(net, x, c, mode[1:])
    finally:
        advanced.Bus = old
