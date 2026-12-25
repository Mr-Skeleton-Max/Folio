"""Bounded training for the two-block U4 model. One process per NPU, one stream at a time."""

from contextlib import nullcontext
from threading import RLock
import torch
import numpy as np
from ooc53 import segment
from overlap import execute
from engine53 import training_head
from improve import Host
from sweep import Ordered, CompactGraph
from advanced import scope, schedule
from tape53 import Tape

_lock = RLock()

# style / fully resident tail tiles / minimum tensor KiB / lookahead MiB /
# batch MiB / suffix width. The choices do not depend on training labels.
THROUGHPUT = ("fgctm", 0, 65536, 768, 224, 4)
COMPACT = ("fg", 0, 1024, 1920, 256, 4)


class Tiered(Host):
    """Autograd within the suffix, RAM checkpoints for the unbounded prefix."""

    def __init__(self, x, c, cut):
        super().__init__(x, c)
        self.cut = cut
        self.hot = {}
        self.tau = (64.0 * 8.0 ** (torch.arange(4) / 3.0)).npu()

    def candidates(self, wr):
        if self.s < self.cut:
            return super().candidates(wr)
        return Tape.candidates(self, wr)

    def put(self, key, x, tail=False):
        if self.s < self.cut:
            return super().put(key, x, tail)
        if self.s + self.n == self.length:
            return
        x = x.reshape(len(x), -1)
        self.hot.setdefault((self.block, key), []).append(x.clone() if tail else x)

    def get(self, key, indices=None):
        if self.s <= self.cut:
            return super().get(key, indices)
        inputs = self.hot[self.block, key][: (self.s - self.cut) // self.n]
        if indices is None:
            return inputs[-1]
        prefix = indices < self.cut
        a = torch.cat(inputs, 0)
        rows = indices - self.cut
        if prefix.any():
            old = super().get(key, indices[prefix])
            rows[prefix] = len(a) + np.arange(len(old))
            a = torch.cat([a, old], 0)
        return a.index_select(0, torch.from_numpy(rows).to(a.device, non_blocking=True))


class Stage(Ordered):
    """Recover the two gathered tensors together for each attention operation."""

    def __init__(self, *args):
        super().__init__(*args)
        self.rebuilt = {}

    def unpack(self, r):
        if isinstance(r, tuple) and r[0] == "kv":
            from advanced import gather

            _, which, parts = r
            kv, flat, right = [self.unpack(v) for v in parts]

            def key(v):
                return id(v[0]) if isinstance(v, tuple) else v.data_ptr()

            k = tuple(key(v) for v in parts)
            if (k, which) in self.rebuilt:
                return self.rebuilt.pop((k, which))
            pair = gather(kv, flat, right.shape[1], right)
            self.rebuilt[k, 1 - which] = pair[1 - which]
            return pair[which]
        return super().unpack(r)

    def finish(self):
        # Complete copies even when a scheduled tensor was not needed.
        self.stream.wait_stream(self.recv)
        self.stream.wait_stream(self.send)


def train(net, x, c, policy, tail_only=False):
    # style, number of fully resident tiles at the end, minimum tensor
    # size in KiB, prefetch and submission budgets in MiB, suffix tiles
    style, keep, minimum, look, flush, width = policy
    first = max(0, len(x) - width * c)
    if first:
        tape = Tiered(x, c, first)
        with torch.no_grad():
            for s in range(0, first, c):
                segment(tape, net, s, False, tail_only)
                # The next tile can read device banks on the same stream.
                # Host history requires completed D2H writes before CPU indexing.
                if not getattr(tape, "seams", None) or tape.states:
                    torch.npu.current_stream().synchronize()
    else:
        tape = CompactGraph(x, c, False)
        tape.offsets = np.full(len(x), -1, np.int32)
    b = Stage(look, minimum, flush, 0)
    tape.bus = b
    b.key = (min(len(x) // c, width), c, policy, bool(first))
    if getattr(net, "fused_replay", False):
        # The fused projection saves a different sequence of tensors.
        b.key += ("fused_replay",)
    if getattr(net, "replay_bank_bytes", None) is not None:
        b.key += ("stream_rank",)
    matrix = getattr(net, "matrix_replay", False)
    if matrix:
        b.key += ("matrix_replay",)
    loss = 0.0
    inputs = []
    for s in range(first, len(x), c):
        spill = s + c * keep < len(x) and not matrix
        b.active = spill
        hooks = (
            torch.autograd.graph.saved_tensors_hooks(b.pack, b.unpack)
            if spill
            else nullcontext()
        )
        with scope(net, style if spill else ""), hooks:
            z, scale = segment(tape, net, s, False, tail_only)
        loss = loss + z * scale
        inputs.extend(tape.inputs)
        b.submit()
    b.begin()
    b.fill()
    if first:
        tape.inputs = inputs
        tape.back(loss, 1.0)
        tape.hot.clear()
    else:
        loss.backward()
    b.finish()
    total = float(loss)
    if matrix and not first:
        tape.routes = {k: v.cpu().numpy() for k, v in tape.routes.items()}
    if len(schedule) > 32:
        schedule.clear()
    schedule[b.key] = b.actual
    tape.stats = dict(
        spilled_mib=b.sizes / 2**20, reused=b.hits, miss=b.misses, prefix=first
    )
    del tape.bus, b, z, loss
    if first:
        terms = []
        for s in range(first - c, -1, -c):
            z, scale = segment(tape, net, s, True, tail_only)
            tape.back(z, scale)
            if matrix:
                terms.append((z.detach(), scale))
            else:
                total += float(z) * scale
            del z
        # Wait once for the entire reverse sweep. Gradient dependencies
        # remain ordered by the training stream and host merge events.
        for z, scale in terms:
            total += float(z) * scale
    else:
        tape.states.clear()
        tape.common.clear()
    return total, tape


def backward_stream(net, raw, chunk=32768, policy=THROUGHPUT, last_only=False):
    """Accumulate one full gradient, caller performs clipping and the optimizer update."""
    if (
        raw.device.type != "cpu"
        or raw.ndim != 1
        or raw.dtype != torch.long
        or not 0 < len(raw) <= 2**24
        or not 512 <= chunk <= 65536
        or chunk % 512
        or len(raw) % chunk
        or net.explore
    ):
        raise ValueError(
            "expected a single CPU int64 stream with complete aligned tiles and final routing"
        )
    if (
        not 0 <= policy[1] < policy[-1]
        or not 1 <= policy[-1] <= 4
        or min(policy[2:5]) <= 0
    ):
        raise ValueError("invalid training memory policy")
    from storage54 import compact

    with _lock, training_head(net, True), execute(), compact(net, policy[0]):
        try:
            return train(net, raw, chunk, policy, last_only)
        except Exception:
            # The pinned pool may be reused by the next invocation.
            torch.npu.synchronize()
            raise
