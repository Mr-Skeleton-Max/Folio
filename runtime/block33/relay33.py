"""Same six-layer block, router, SWA and reader. Two rotating tied-key hops in the shallow path."""

from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from stack import linear, norm
from read33 import Carry

root = Path(__file__).resolve().parents[1]
for directory in ("heads26", "relay27"):
    sys.path.append(str(root / directory))
from model27 import Hop, phase
from rotation import Heads
from data27 import batch27


class Relay33(Carry):
    def __init__(self, seed, kind):
        assert kind == "L"
        super().__init__(seed, kind)
        torch.manual_seed(seed + 27000)
        self.net.layers[0] = Hop()
        self.net.layers[1] = Hop()
        self.recode = nn.Linear(192, 96, bias=False)
        self.read_state = nn.Linear(96, 256, bias=False)
        self.mixhop = nn.Parameter(torch.tensor([0.6, 0.12, 0.35]))
        del self.second
        self.cut_relay = False

    def state(self, x, xx, phrase, history, layout, group):
        a, b = self.net.layers[0](xx, history, layout, group)
        msg = F.normalize(
            linear(torch.cat((a, b), -1).bfloat16(), self.recode).float(), dim=-1
        )
        c, d = self.net.layers[1](xx, msg, layout, group)
        memory = a + self.mixhop[0] * b
        if not self.cut_relay:
            memory = memory + self.mixhop[1] * c + self.mixhop[2] * d
        memory = F.normalize(memory, dim=-1)
        h = (
            x
            + linear(phrase, self.mix) * 0.04
            + linear(memory.bfloat16(), self.read_state) * 0.25
        )
        return h, memory

    def features(self, raw, pattern=None):
        x = self.net.embed(raw.npu()).bfloat16()
        xx = norm(x, self.unit)
        t = raw.size(1)
        r = F.pad(linear(xx, self.reduce), (0, 0, 7, 0))
        phrase = torch.cat([r[:, i : i + t] for i in range(8)], -1)
        local = F.normalize(linear(phrase, self.first).float(), dim=-1)
        history = F.normalize(
            linear(F.pad(phrase[:, :, :224], (0, 32)), self.write).float(), dim=-1
        )
        layout = Heads(raw, self.unit.device, True)
        group = phase(raw).npu().bool()[..., None]
        h, self.memory = self.state(x, xx, phrase, history, layout, group)
        return h, local, history

    def ask25(self, h, q):
        return self.memory.index_select(1, q - 7)


def overwrites(books, rng, t, b, step):
    scene = int(rng.integers(1 << 48))
    d = int(rng.integers(4))
    depth = d % 2 if step <= 1000 else ([0, 1, 2, 2][d] if t <= 1024 else d)
    n = 3 if t == 512 else min(32, t // 128)
    return batch27(books, scene, t, b, n, depth)[:3]


class RotationStream:
    """One last write per type and head group, plus the sliding window."""

    def __init__(self):
        self.counts = {}
        self.live = [[] for _ in range(2)]
        self.scales = [1.0, 1.0]
        self.kv = {}

    def prepare(self, ids, pos, device):
        self.masks = []
        self.index = 0
        fresh = []
        for token, t in zip(ids.tolist(), pos.tolist()):
            n = self.counts.get(token, 0)
            self.counts[token] = n + 1
            fresh.append((token, t, n))
        group = torch.tensor(
            [max(0, n - 2) % 2 for _, _, n in fresh], dtype=torch.bool, device=device
        )[None, :, None]
        for g in range(2):
            union = self.live[g] + [
                (token, t, n == 0 or (n - 1) % 2 == g) for token, t, n in fresh
            ]
            times = torch.tensor([row[1] for row in union])
            until = times + 64
            last = {}
            for i in range(len(union) - 1, -1, -1):
                token, t, write = union[i]
                if write:
                    until[i] = max(t + 64, last.get(token, 2**60))
                    last[token] = t
            mask = (times[None, :] > pos[:, None]) | (until[None, :] < pos[:, None])
            keep = (until > pos[-1]).nonzero().flatten()
            if int(pos[0]) % 64 == 0:
                import math

                self.scales[g] = max(
                    1.0, math.log(len(self.live[g]) + 64) / math.log(2048)
                )
            self.live[g] = [union[i] for i in keep.tolist()]
            self.masks.append((mask[None, None].to(device), keep.to(device)))
        return group

    def apply(self, q, k, v):
        import torch_npu

        out = []
        for g, (mask, keep) in enumerate(self.masks):
            key = self.index, g
            a, b, c = [x[:, :, 2 * g : 2 * g + 2].contiguous() for x in (q, k, v)]
            if key in self.kv:
                oldk, oldv = self.kv[key]
                b = torch.cat([oldk, b], 1)
                c = torch.cat([oldv, c], 1)
            self.kv[key] = (b.index_select(1, keep), c.index_select(1, keep))
            a = a * self.scales[g]
            if a.size(1) == 1:
                w = ((a.float() * b.float()).sum(-1) * 0.125).softmax(1)
                result = (w[..., None] * c.float()).sum(1, keepdim=True).bfloat16()
            else:
                result = torch_npu.npu_fusion_attention(
                    a.view(1, -1, 128),
                    b.view(1, -1, 128),
                    c.view(1, -1, 128),
                    2,
                    "BSH",
                    atten_mask=mask.contiguous(),
                    scale=0.125,
                    keep_prob=1.0,
                    sparse_mode=1,
                    inner_precise=1,
                )[0].view(1, -1, 2, 64)
            out.append(result)
        self.index += 1
        return torch.cat(out, dim=2)
