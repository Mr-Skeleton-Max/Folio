import torch
from model import Model, select
from stack import Stack, linear, norm, prepare, transfer
from torch import nn
from torch.nn import functional as F

class Joint(Model):
    def __init__(self, seed, ledger=False, *, shallow=None):
        super().__init__("dense", seed)
        self.net = Stack("DDWWWF", seed=seed)
        self.first = nn.Linear(256, 96, bias=False)
        self.second = nn.Linear(256, 96, bias=False)
        # Draw the shared model and both address projections in the same order for both runs.
        shallow = shallow or ("LL" if ledger else "DD")
        if shallow not in ("DD", "DL", "LD", "LL"):
            raise ValueError(shallow)
        self.ledger = "L" in shallow
        if self.ledger:
            other = Stack("LLWWWF", seed=seed)
            for i, kind in enumerate(shallow):
                if kind == "L":
                    self.net.layers[i] = other.layers[i]
            self.net.pattern = shallow + "WWWF"
        self.register_buffer("unit", torch.ones(256))
        self.register_buffer("powers", torch.exp2(-torch.arange(1, 13).float()))
        self.offset = nn.Parameter(torch.tensor([4.0, 3.0, 2.0, 0.0]))
        self.cold = nn.Parameter(torch.tensor([0.0, 0.0, -1.0, -2.0]))
        self.register_buffer("scale_conf", torch.tensor([1.0, 1.0, 0.5, 0.0]))
    def bank(self, z, raw, qcpu):
        b, t = raw.shape
        q = qcpu.npu()
        w = transfer(
            prepare(raw, "W", 64, 256 if t <= 2048 else 512, reuse_static=True),
            self.net,
        )["W"]
        for layer in self.net.layers[2:-1]:
            z = layer(z, w)
        layer = self.net.layers[-1]
        a, k, v = linear(norm(z, layer.attn), layer.qkv).view(b, t, 3, 4, 64).unbind(2)

        def pos(y, unit):
            c, p = norm(y, unit).chunk(2, -1)
            return torch.cat((c, self.rotate(p)), -1)

        return (
            z.index_select(1, q),
            pos(a, layer.q).index_select(1, q),
            pos(k, layer.k).flatten(2),
            v.contiguous().flatten(2),
            q,
        )
