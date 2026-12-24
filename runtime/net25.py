import torch
from network import Joint, select
from stack import linear, norm, prepare, transfer
from torch import nn
from torch.nn import functional as F

class Model25(Joint):
    def __init__(self, seed, kind):
        super().__init__(seed, shallow=kind * 2)
        torch.manual_seed(seed + 25100)
        self.reduce = nn.Linear(256, 32, bias=False)
        self.mix = nn.Linear(256, 256, bias=False)
        self.write = nn.Linear(256, 96, bias=False)
        self.gain = nn.Parameter(torch.tensor(8.0))
        with torch.no_grad():
            self.offset[0] = 9.0
        self.mode25 = kind
    def ask25(self, h, q):
        return F.normalize(
            linear(norm(h.index_select(1, q - 7), self.unit), self.second).float(),
            dim=-1,
        )
