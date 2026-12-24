import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stack import Stack, prepare, transfer, linear, norm
from network import select
from read33 import MultiSpan
from direction33 import Directional
from times33 import Times
import regions as reg


class Dense(Stack):
    def __init__(self, seed):
        super().__init__("FFFFFF", seed)

    def forward(self, raw, qcpu):
        layout = transfer(prepare(raw, "F", 64, 512, reuse_static=True), self)["F"]
        x = self.embed(raw.npu()).bfloat16()
        for layer in self.layers:
            x = layer(x, layout)
        y = linear(norm(x.index_select(1, qcpu.npu()), self.final), self.embed).float()
        return y, None, {}


class Sparse(Directional):
    window = 24
    balanced = "wide"
    fixed_reader = True
    explore = 0

    def __init__(self, seed):
        super().__init__(seed, "L")
        torch.manual_seed(29500 + seed)
        self.net.layers[0] = Times()
        torch.nn.utils.parametrize.register_parametrization(
            self.first, "weight", MultiSpan()
        )
        # Do not start with a hardwired copy boost or preferred within-page slot.
        # Let the joint vocabulary loss decide whether to use the remote value.
        with torch.no_grad():
            self.offset.zero_()
            self.gain.zero_()
        self.threshold = nn.Parameter(torch.tensor(0.16))
        # Per-token salience and relative time weights for both sides of the address.
        self.gate = nn.Linear(256, 2, bias=False)
        self.affinity = nn.Linear(3, 2, bias=False)
        nn.init.zeros_(self.affinity.weight)
        self.lag = nn.Parameter(torch.zeros(self.window, 2))
        self.register_buffer(
            "sign", (2 * torch.randint(2, (self.window, 96)) - 1).float()
        )

    def align(self, h, hist, mem, trail=None):
        x = norm(h, self.unit)
        query = mem + 0.12 * F.normalize(linear(x, self.second).float(), dim=-1)
        stats = torch.stack(
            [(hist * mem).sum(-1), mem.square().sum(-1), hist.square().sum(-1)], -1
        )
        gates = linear(x, self.gate).float() + self.affinity(stats)
        w = self.window
        pair = torch.cat([hist, query, gates], -1)
        allx = (
            F.pad(pair, (0, 0, w - 1, 0))
            if trail is None
            else torch.cat([trail, pair], 1)
        )
        # Relative sign binding preserves the order of the pooled states.
        if getattr(self, "device_windows", False):
            from fast35 import window

            windows = window(allx, w)
        else:
            windows = allx.unfold(1, w, 1).transpose(-1, -2)
        val = windows[..., :192].reshape(*h.shape[:2], w, 2, 96)
        logits = windows[..., 192:] + self.lag
        weights = logits.softmax(2)
        pooled = (val * weights[..., None] * self.sign[:, None, :]).sum(2)
        key, ask = F.normalize(pooled, dim=-1, eps=1e-5).unbind(2)
        return key, ask, allx[:, 1 - w :].clone()

    def locate35(self, k, history, ask, qcpu):
        b, t, _ = k.shape
        host = (
            torch.cat([k.detach(), history.detach(), ask.detach()], 1)
            .float()
            .cpu()
            .numpy()
        )
        key, h, a = host[:, :t], host[:, t : 2 * t], host[:, 2 * t :]
        q = qcpu.numpy()
        wr = reg.encode(key, h, self.balanced)
        rd = reg.encode(key[:, q], a, self.balanced)
        raw = reg.predecessors(wr, rd, q)
        if self.training and self.explore:
            # Probe additional sign buckets on the least certain bits, never the full prefix.
            channels = np.concatenate(
                [
                    key[:, q, 16:32],
                    key[:, q, 32:48] + 0.125 * a[:, :, 32:48],
                    a[:, :, 48:64],
                ],
                -1,
            )
            bits = np.abs(channels.reshape(b, len(q), 3, 16)).argsort(-1)
            for i in range(self.explore):
                extra = rd.copy()
                extra[..., 1:] ^= (1 << bits[..., i]).astype(rd.dtype)
                raw = np.concatenate(
                    [raw, reg.predecessors(wr, extra, q)[:, :, 1:]], axis=2
                )
        ids = reg.unique(raw)
        loc, hist = reg.quant(key), reg.quant(h)
        ix = (np.arange(b)[:, None, None], ids.clip(min=0))
        score = reg.scores(loc[ix], hist[ix], loc[:, q], reg.quant(a))
        score[ids < 0] = -(2**30)
        slots = reg.choose(ids, score)
        self.candidates = ids
        return torch.from_numpy(ids).npu(), torch.from_numpy(slots).npu()

    def forward(self, raw, qcpu):
        h, k, hist = self.features(raw)
        history, ask, _ = self.align(h, hist, self.memory)
        q = qcpu.npu()
        ask = ask.index_select(1, q)
        ids, slots = self.locate35(k, history, ask, qcpu)
        safe = ids.clamp_min(0)
        key = self.quant(k)
        loc = (select(key, safe) * key.index_select(1, q)[:, :, None]).sum(-1)
        sim = (select(self.quant(history), safe) * self.quant(ask)[:, :, None]).sum(-1)
        logits = (48 * loc + F.softplus(18 * (sim - self.threshold))).masked_fill(
            ids < 0, -1e4
        )
        idx = slots.clamp_min(0)
        chosen = ids.gather(-1, idx).masked_fill(slots < 0, -1)
        conf = logits.log_softmax(-1).gather(-1, idx) + 24 * (loc.gather(-1, idx) - 1)
        z = self.read(self.bank33(h, raw, qcpu), chosen, conf, "joint")
        return z, chosen, {}


def build(name, seed):
    return {"sparse": Sparse, "dense": Dense}[name](seed)
