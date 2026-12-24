"""Optional fused accelerator rerank on a dedicated stream while local attention executes."""

import ctypes as C
from pathlib import Path
import numpy as np
import torch
from fusion35 import launch
from memory69 import state_op
from group33 import check


class Rerank:
    def __init__(self, s, dev):
        self.dev = dev
        self.stream = torch.npu.Stream(device=dev)
        self.records = torch.empty((512, 4096), dtype=torch.float32, pin_memory=True)
        self.inputs = torch.empty(304 + 512 * 480, dtype=torch.float32, pin_memory=True)
        self.inputs[:301].copy_(torch.from_numpy(s.weights69))
        self.inputs[301:304].zero_()
        self.fn = C.CDLL(
            str(Path(__file__).with_name("librank69.so"))
        ).aclrtlaunch_rank69
        ref = state_op()
        self.fn.argtypes, self.fn.restype = ref.argtypes, ref.restype
        self.fetch = C.CDLL(str(Path(__file__).with_name("libindex69.so"))).fetch69
        self.fetch.argtypes = [C.c_ulong, C.c_int, C.c_int64, C.c_int] + [
            C.c_void_p
        ] * 3
        self.fetch.restype = C.c_int

    @torch.no_grad()
    def query(self, s, t, key, ask, chosen, confidence, out):
        n = len(key)
        buf = self.inputs[304:].view(512, 480).numpy()[:n]
        buf[:, :288] = key
        buf[:, 384:] = ask
        torch.npu.set_device(self.dev)
        with torch.npu.stream(self.stream):
            rows = self.records[:n].to(self.dev, non_blocking=True)
            args = self.inputs[: 304 + n * 480].to(self.dev, non_blocking=True)
            y = args.new_empty((n, 8))
            launch(self.fn, rows, args, y, n, 64)
            result = y.cpu().numpy()
        chosen[:] = result[:, :4]
        confidence[:] = result[:, 4:]
        reads = self.fetch(
            s.ctx,
            s.fd[1],
            t,
            n,
            s.arena.ctypes.data,
            chosen.ctypes.data,
            out.ctypes.data,
        )
        check(reads)
        return reads
