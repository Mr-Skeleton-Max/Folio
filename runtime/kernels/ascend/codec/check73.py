"""Paired 128K decode check, same weights and prompt as block71, real O_DIRECT extents."""

import os, sys, tempfile, ctypes as C
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
import serve, engine71
from scan73 import HalfScan
from task73 import probes
from fusion35 import launch
from types import MethodType

here = Path(__file__).resolve().parent


@lru_cache(None)
def get_io(bits):
    lib = C.CDLL(str(here / f"libio73_{bits}.so"))
    ref = engine71.ops()[-1]
    for k in ["append71", "load71", "finish71"]:
        getattr(lib, k).argtypes = getattr(ref, k).argtypes
    return lib


@lru_cache(None)
def halfkernel():
    return C.CDLL(str(here / "libledger73.so")).aclrtlaunch_times73


def step_half(self, token, hist):
    assert 0 <= token < 32000 and self.raw.dtype == torch.float16
    x = torch.cat((hist.flatten(), self.params))
    result = torch.empty_like(hist)
    # The generic launch wrapper takes opaque pointers in 32-bit storage units.
    launch(self.times, x, self.raw.view(torch.float32), result, 1, token)
    return result


def engine(net, tmp, bits, half):
    e = engine71.disk_engine(net, tmp)
    for u in (e.a, e.b):
        if bits < 16:
            u.directory.io = get_io(bits)
        if half:
            op = halfkernel()
            op.argtypes, op.restype = u.shallow.times.argtypes, u.shallow.times.restype
            u.shallow.times = op
            u.shallow.recall = MethodType(step_half, u.shallow)
            raw = u.shallow.raw.half()
            u.shallow.raw = raw
            u.matrix = u.shallow.matrix = [
                raw[: 32000 * 384].view(-1, 4, 96),
                raw[32000 * 384 :].view(-1, 1, 96),
            ]
            u.model = HalfScan(u)
    return e


@torch.no_grad()
def run(card, cases):
    serve.setup(card)
    torch.use_deterministic_algorithms(True)
    x = serve.data()
    net = serve.model("folio")
    for case in cases:
        half, bits = map(int, case.split("-"))
        size = 1024 + bits * 256
        for task in ["lm", "copy"]:
            with tempfile.TemporaryDirectory(dir=os.environ.get("FOLIO_SSD", "/tmp")) as tmp:
                serve.disk_engine = lambda net, tmp: engine(net, tmp, bits, half)
                e = serve.open_engine(net, "folio", tmp)
                try:
                    stop = 131072 - (256 if task == "lm" else 2048)
                    for i in range(0, stop, 8192):
                        e.prefill(x[i : min(i + 8192, stop)])
                    serve.flush(e)
                    if task == "lm":
                        z = torch.stack(
                            [
                                e.step([int(t)])[0].view(-1).clone()
                                for t in x[stop:131072]
                            ]
                        ).float()
                        gold = torch.from_numpy(x[stop + 1 : 131073]).npu()
                        assert torch.isfinite(z).all()
                        stats = dict(
                            ce=float(torch.nn.functional.cross_entropy(z, gold)),
                            hit=int((z.argmax(-1) == gold).sum()),
                            pred=z.argmax(-1).tolist(),
                        )
                    else:
                        rows = probes(e, x)
                        stats = {
                            k: sum(a[k] for a in rows)
                            for k in ["first", "exact", "right", "n"]
                        }
                        stats["pred"] = sum([a["pred"] for a in rows], [])
                    serve.flush(e)
                    assert e.t == 131072
                    count = 0
                    for u in (e.a, e.b):
                        assert os.fstat(u.store.fd[1]).st_size == size * e.t // 4
                        assert os.fstat(u.store.fd[0]).st_size == 0
                        assert torch.isfinite(u.shallow.raw).all()
                        count += u.shallow.raw.numel() * u.shallow.raw.element_size()
                    serve.emit(
                        case=case, task=task, extent=size, state_bytes=count, **stats
                    )
                finally:
                    e.close()
    serve.emit(passed=True)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:])
