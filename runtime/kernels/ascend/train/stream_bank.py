"""Optional, byte-capped history for 32k replay with a single suffix tile."""

import scatter57
import torch
import torch.nn.functional as F
from late56 import Late
from plan56 import Prefetch

from .native import launch


def gather(kv, flat, width, right):
    assert (
        kv.shape[1] == 512
        and right.shape == (flat.numel() // width, width, 4, 1)
        and flat.numel() % width == 0
        and kv.dtype == right.dtype == torch.bfloat16
        and flat.numel() % 32 == 0
    )
    k = kv.new_empty((flat.numel() // width, width, 256))
    v = torch.empty_like(k)
    launch("gather_ledger", (kv, right, flat.int(), k, v), flat.numel(), len(kv))
    return k, v


class HeadLate(Late):
    backward = staticmethod(scatter57.backward_heads)


class LedgerLate(Late):
    @staticmethod
    def backward(ctx, dy):
        return scatter57.backward(ctx, dy, collect=gather)


class Cached(Prefetch):
    """Admit row families, charging the actual device values and adjoints.

    Nonresident families use the standard pinned-host path. Historical
    leaves are detached per tile and their adjoints merge on the NPU
    stream before the producing tile is replayed.
    """

    def __init__(self, *args):
        super().__init__(*args)
        if self.length - self.cut != self.n:
            raise ValueError("device banks need a one-tile suffix")
        self.banks = {}
        self.pending_rows = []
        self.used = 0
        # Allocate in reuse order across both modules. A KV row can
        # serve several reads while its adjoint merges asynchronously.
        self.admit = set()
        self.host_adjoint_bytes = 0
        left = self.limit
        self.direct_codes = (
            getattr(self, "direct_codes", False) and left >= 2 * self.cut * 240 * 6
        )
        # A seam feeds only the very next tile. Reserve detached values and
        # gradients for six SWA halos, two alignment tails and three filters.
        seam_bytes = (
            2
            * (self.cut // self.n)
            * (6 * 64 * 512 * 2 + 2 * 23 * 192 * 4 + 3 * 7 * 32 * 4)
        )
        self.seams = None
        if (
            self.direct_codes
            and left >= 2 * self.cut * (240 * 6 + 512 * 4) + seam_bytes
        ):
            self.seams = {}
            self.used += seam_bytes
            left -= seam_bytes
        self.code_dtype = torch.bfloat16 if self.direct_codes else torch.int8
        for key, cost in (
            ("code", self.cut * 240 * ((2 if self.direct_codes else 1) + 4)),
            ("read", self.cut * 512 * 2),
            ("read_grad", self.cut * 512 * 2),
            ("state", self.total_live * 480 * (4 + 4)),
            (1, self.total_live * 512 * (2 + 2)),
        ):
            for block in range(2):
                if cost <= left:
                    self.admit.add((block, key))
                    left -= cost

        # The lower reader has already scored all 64 candidates during
        # the prefix pass. Save its FP32 dot products, gate intermediates,
        # output and parameters when they fit. No upper scores exist yet.
        score_bytes = (
            self.cut * (4 * 64 + 6 * 64 + 16) + 16 * (self.cut // self.n)
        ) * 4
        self.replay_scores = None
        if self.direct_codes and left >= score_bytes:
            self.replay_scores = {}
            self.used += score_bytes
            left -= score_bytes

        # Two BF16 residuals, two Ledger outputs and the four FP32
        # FlashAttention statistics. Keep them only after all banks fit.
        self.keep_replay = self.direct_codes and left >= self.cut * 2560

    def checkpoint(self, x):
        if not self.keep_replay:
            return super().checkpoint(x)
        self.used += x.untyped_storage().nbytes()
        if self.used > self.limit:
            raise RuntimeError("unexpected checkpoint allocation")
        return x.detach()

    @property
    def host_bytes(self):
        return super().host_bytes + self.host_adjoint_bytes

    def put(self, key, x, tail=False):
        tag = self.block, key
        if tail and self.seams is not None:
            if self.s >= self.cut:
                return
            slot = (*tag, self.s)
            if self.reverse:
                leaf = self.seams.pop(slot)
                if leaf.grad is not None:
                    self.outputs.append((x, leaf.grad))
                    self.received -= leaf.grad.nbytes
            else:
                self.seams[slot] = x.detach().clone()
            return
        if self.s >= self.cut or tail or tag not in self.admit:
            return super().put(key, x, tail)
        compact = key in ("state", 1)
        if not self.s and not self.reverse:
            size = self.total_live if compact else self.cut
            shape = size, x.numel() // self.n
            dtype = self.code_dtype if key == "code" else x.dtype
            buf = x.new_empty(shape, dtype=dtype)
            self.used += buf.nbytes
            if key == "read" and (self.block, "read_grad") not in self.admit:
                grad = torch.zeros(shape, dtype=x.dtype, device="cpu", pin_memory=True)
                self.host_adjoint_bytes += grad.nbytes
            else:
                grad = x.new_zeros(shape)
                self.used += grad.nbytes
            if self.used > self.limit:
                raise ValueError("unexpected U4 bank layout")
            self.banks[tag] = buf, grad
        x = x.reshape(self.n, -1)
        start = self.s
        if compact:
            keep, start = self.active[self.s]
            if "take" not in self.common:
                self.common["take"] = self.upload(torch.from_numpy(keep))
            x = x.index_select(0, self.common["take"])
        buf, grad = self.banks[tag]
        if self.reverse:
            g = grad.narrow(0, start, len(x))
            self.outputs.append((x, g))
            # The split/async engines count all adjoints as transfers.
            if not g.is_cpu:
                self.received -= g.nbytes
        else:
            v = (
                (x * 256).round().to(torch.int8)
                if key == "code" and not self.direct_codes
                else x
            )
            buf.narrow(0, start, len(x)).copy_(v.detach())

    def get(self, key, indices=None):
        tag = self.block, key
        if indices is None and self.seams is not None:
            leaf = self.seams[(*tag, self.s - self.n)]
            if torch.is_grad_enabled():
                leaf.requires_grad_()
            return leaf
        if tag not in self.banks:
            return super().get(key, indices)
        bank, grad = self.banks[tag]
        rows = self.map[indices] if key in ("state", 1) else indices
        ids = torch.from_numpy(rows)
        sel = self.upload(ids)
        y = bank.index_select(0, sel)
        if key == "code":
            y = y.float() if self.direct_codes else y.float() / 256
        if torch.is_grad_enabled():
            y.requires_grad_(True)
            if grad.is_cpu:
                self.inputs.append((y, grad, ids, key))
            else:
                self.pending_rows.append((y, grad, sel))
        return y

    def back(self, loss, scale):
        super().back(loss, scale)
        with torch.no_grad():
            for y, grad, sel in self.pending_rows:
                if y.grad is not None and len(sel):
                    width = grad.size(1)
                    assert grad.size(0) < 2**22 and (width, grad.dtype) in [
                        (512, torch.bfloat16),
                        (480, torch.float32),
                        (240, torch.float32),
                    ]
                    launch(
                        "merge_rows",
                        (
                            grad,
                            F.pad(sel.int(), (0, -len(sel) % 16)),
                            y.grad.contiguous(),
                        ),
                        len(sel),
                        grad.size(0) * 1024 + width,
                    )
        self.pending_rows.clear()
        if self.s == 0:
            self.stats["device_bank_mib"] = self.used / 2**20
            assert not self.replay_scores and not self.seams
            self.banks.clear()
