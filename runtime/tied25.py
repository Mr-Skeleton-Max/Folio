"""One tied state layer in place of the first shallow block. No extra recurrent or attention state."""

import torch
from delta_ascend import delta
from stack import linear, norm, prepare, transfer
from torch import nn
from torch.nn import functional as F

from net25 import Model25


class TiedState(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.key = nn.Linear(256, 256, bias=False)
        self.read = nn.Linear(96, 256, bias=False)
        self.cancel = nn.Parameter(torch.tensor(0.0))
        if kind == "D":
            self.rates = nn.Linear(256, 8, bias=False)
            self.decay = nn.Parameter(torch.full((4,), -6.0))
        else:
            self.temperature = nn.Parameter(torch.full((4,), 12.0))

    def forward(self, x, code, layout):
        b, t, _ = x.shape
        r = linear(x, self.key).view(b, t, 4, 64).float()
        # Each of four heads carries 48 dims. Both backbones see the same code.
        val = code.view(b, t, 2, 48).repeat(1, 1, 2, 1)
        if self.kind == "D":
            key = F.normalize(r, dim=-1).transpose(1, 2).contiguous()
            v = F.pad(val, (0, 80)).transpose(1, 2).contiguous()
            g, w = linear(x, self.rates).float().chunk(2, -1)
            beta = (w - 1.0).sigmoid()
            g = -F.softplus(self.decay + g)

            def heads(a):
                return a.transpose(1, 2).unsqueeze(-1).contiguous()

            y = delta(key, key, v, heads(beta), heads(g)) * 8
            result = y.transpose(1, 2)[..., :48]
            # Exact subtraction of this row's own write (unit key).
            result = result - beta[..., None] * val
        else:
            # Content-only first head group, the next layer retains split-horizon scoring.
            k = F.normalize(r[..., :32], dim=-1)
            k = F.pad(
                k * self.temperature.clamp_min(1.0)[None, None, :, None], (0, 32)
            ).bfloat16()
            result = layout.apply(k, k, F.pad(val, (0, 16)).bfloat16())[
                ..., :48
            ].float()
        y = result.reshape(b, t, 2, 96).mean(2) - self.cancel * code
        return F.normalize(y, dim=-1, eps=1.0e-5)


class Tied25(Model25):
    def __init__(self, seed, kind):
        super().__init__(seed, kind)
        self.net.layers[0] = TiedState(kind)

    def features(self, raw, pattern=None):
        x = self.net.embed(raw.npu()).bfloat16()
        xx = norm(x, self.unit)
        reduced = linear(xx, self.reduce)
        t = x.size(1)
        r = F.pad(reduced, (0, 0, 7, 0))
        phrase = torch.cat([r[:, i : i + t] for i in range(8)], dim=-1)
        local = F.normalize(linear(phrase, self.first).float(), dim=-1)
        # Predictable cue identity and preceding phrase use different channels.
        context = F.pad(phrase[:, :, :224], (0, 32))
        history = F.normalize(linear(context, self.write).float(), dim=-1)
        pattern = pattern or self.mode25
        layout = None
        if pattern != "D":
            layout = transfer(
                prepare(raw, pattern, 64, 256 if t <= 2048 else 512), self.net
            )[pattern]
        block = self.net.layers[0]
        self.memory = block(xx, history, layout)
        z = (
            x
            + linear(phrase, self.mix) * 0.04
            + linear(self.memory.bfloat16(), block.read) * 0.25
        )
        h = self.net.layers[1](z, layout)
        return h, local, history

    def ask25(self, h, q):
        base = self.memory.index_select(1, q - 7)
        correction = super().ask25(h, q)
        return F.normalize(base + 0.15 * correction, dim=-1)
