"""Bounded, file-backed incremental index and KV store for one stream."""

import mmap
import os
import tempfile
import numpy as np
import regions as reg

PAGE = 4096
RECORD = np.dtype(
    [("position", "<i8"), ("key", "i1", 96), ("history", "i1", 96), ("pad", "u1", 56)]
)
assert RECORD.itemsize * reg.R == PAGE


class Store:
    balanced = False
    threshold = None

    def __init__(self, path, direct=False):
        self.fd = []
        for name in ["index", "values"]:
            self.fd.append(
                os.open(
                    os.path.join(path, name),
                    os.O_RDWR | os.O_CREAT | os.O_EXCL | (os.O_DIRECT if direct else 0),
                    0o600,
                )
            )
        os.ftruncate(self.fd[0], 4 * 65536 * PAGE)
        self.cursor = np.zeros(4 * 65536, np.uint8)
        self.scratch = mmap.mmap(-1, PAGE)
        self.pending = bytearray(PAGE)
        self.nkv = self.nkeys = 0
        self.io = dict(index_read=0, index_write=0, kv_read=0, kv_write=0)

    def close(self):
        for f in self.fd:
            os.close(f)
        self.scratch.close()

    def page(self, file, no, write=False):
        if write:
            n = os.pwrite(self.fd[file], self.scratch, no * PAGE)
        else:
            n = os.preadv(self.fd[file], [self.scratch], no * PAGE)
        if n != PAGE:
            raise IOError((file, no, write, n))
        self.io[("index", "kv")[file] + ("_write" if write else "_read")] += 1

    def append(self, data):
        assert len(data) == 1024
        off = self.nkv % 4 * 1024
        self.pending[off : off + 1024] = data
        self.nkv += 1
        if self.nkv % 4 == 0:
            self.scratch[:] = self.pending
            self.page(1, self.nkv // 4 - 1, True)

    def bucket(self, i, a):
        return (reg.OFFSETS[i] if self.balanced == "wide" else i * 65536) + int(a)

    def put(self, j, addr, key, hist):
        assert j == self.nkeys and j + 1 < self.nkv
        row = np.frombuffer(self.scratch, dtype=RECORD)
        for i, a in enumerate(addr):
            page = self.bucket(i, a)
            c = int(self.cursor[page])
            if c:
                self.page(0, page)
            else:
                self.scratch[:] = bytes(PAGE)
            slot = c % 16
            row["position"][slot] = j + 1
            row["key"][slot] = key
            row["history"][slot] = hist
            self.page(0, page, True)
            self.cursor[page] = 1 + slot
        self.nkeys += 1

    def records(self, addresses):
        raw = np.zeros((4, 16), dtype=RECORD)
        for i, a in enumerate(addresses):
            page = self.bucket(i, a)
            if self.cursor[page]:
                self.page(0, page)
                raw[i] = np.frombuffer(self.scratch, dtype=RECORD)
        return raw

    def values(self, chosen):
        output = np.zeros((4, 4096), np.uint8)
        for i, j in enumerate(chosen):
            if j >= 0:
                self.page(1, (j + 1) // 4)
                output[i] = np.frombuffer(self.scratch, np.uint8)
        return output

    def search(self, t, key, ask):
        assert self.nkeys == max(t - 65, 0) and self.nkv == t
        raw = self.records(reg.encode(key, ask, self.balanced))
        flat = raw.reshape(-1)
        idx = np.argsort(-flat["position"], kind="stable")
        rows = flat[idx]
        ids = rows["position"].copy() - 1
        ids[1:] = np.where(ids[1:] == ids[:-1], -1, ids[1:])
        loc = (rows["key"].astype(np.int32) * reg.quant(key)).sum(-1)
        score = reg.scores(rows["key"], rows["history"], reg.quant(key), reg.quant(ask))
        score[ids < 0] = -(2**30)
        pick = reg.choose(ids, score)
        valid = pick >= 0
        chosen = np.where(valid, ids[pick], -1)
        output = self.values(chosen)
        scaled = score.astype(np.float32) * (12.0 / reg.SCALE**2)
        if self.threshold is not None:
            history = (score.astype(np.float32) - 4 * loc) / reg.SCALE**2
            scaled = 48 * loc / reg.SCALE**2 + np.logaddexp(
                0, 18 * (history - self.threshold)
            )
        scaled[ids < 0] = -1e4
        weights = scaled - scaled.max()
        conf = (
            weights[pick]
            - np.log(np.exp(weights).sum())
            + 24 * (loc[pick] / reg.SCALE**2 - 1)
        )
        return chosen, np.where(valid, conf, 0).astype(np.float32), output


def check(direct, variant=False):
    import json

    t = 512
    rng = np.random.default_rng(33)
    k, a = rng.standard_normal((2, t, 96), dtype=np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    k[240:330] = k[0]
    k[400:490] = k[0]
    k[490:] = k[:22]
    a[490:] = a[:22]
    data = rng.integers(256, size=(t, 1024), dtype=np.uint8)
    addr = reg.encode(k, a, variant)
    ids = reg.unique(reg.predecessors(addr[None], addr[None], np.arange(t)))[0]
    l, h = reg.quant(k), reg.quant(a)
    scores = reg.scores(l[ids], h[ids], l, h)
    scores[ids < 0] = -(2**30)
    picks = reg.choose(ids, scores)
    expected = np.where(picks >= 0, np.take_along_axis(ids, picks, -1), -1)
    with tempfile.TemporaryDirectory() as path:
        store = Store(path, direct)
        store.balanced = variant
        for i in range(t):
            j = i - 66
            if j >= 0:
                store.put(j, addr[j], l[j], h[j])
            got, conf, kv = store.search(i, k[i], a[i])
            assert np.array_equal(got, expected[i]), (i, got, expected[i])
            for r, j in enumerate(got):
                if j >= 0:
                    p = (j + 1) // 4 * 4
                    assert kv[r].tobytes() == data[p : p + 4].tobytes()
            store.append(data[i].tobytes())
        store.close()
        print(
            json.dumps(
                dict(
                    direct=direct,
                    steps=t,
                    pages=int((expected >= 0).sum()),
                    io=store.io,
                    ok=True,
                )
            )
        )


if __name__ == "__main__":
    import sys

    check("--direct" in sys.argv, "wide" if "--wide" in sys.argv else False)


class Resident(Store):
    """Reference only. Preserve the very same record layout and ranking."""

    def __init__(self, path):
        super().__init__(path)
        self.pages = {}

    def page(self, file, no, write=False):
        if write:
            self.pages[file, no] = self.scratch[:]
        else:
            self.scratch[:] = self.pages[file, no]
        self.io[("index", "kv")[file] + ("_write" if write else "_read")] += 1
