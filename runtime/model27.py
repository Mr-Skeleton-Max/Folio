import torch
from torch import nn
from torch.nn import functional as F
from stack import linear, norm
from net25 import Model25
from rotation import Heads

def phase(raw):
    """Group that received the most recent write, before writing the current occurrence."""
    ids, order = raw.sort(stable=True, dim=1)
    new = torch.ones_like(ids, dtype=torch.bool)
    new[:, 1:] = ids[:, 1:] != ids[:, :-1]
    col = torch.arange(raw.size(1))[None]
    rank = col - torch.where(new, col, 0).cummax(1).values
    return torch.empty_like(order).scatter_(1, order, (rank - 2).clamp_min(0) % 2)

class Hop(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(256, 256, bias=False)
        self.temp = nn.Parameter(torch.full((4,), 12.0))
        self.cancel = nn.Parameter(torch.tensor(1.0))

    def forward(self, xx, code, layout, group):
        b, t, _ = xx.shape
        r = linear(xx, self.key).view(b, t, 4, 64).float()
        k = (
            F.normalize(r[..., :32], dim=-1)
            * self.temp.clamp_min(1.0)[None, None, :, None]
        )
        k = F.pad(k, (0, 32)).bfloat16()
        v = code.view(b, t, 2, 48).repeat(1, 1, 2, 1)
        y = layout.apply(k, k, F.pad(v, (0, 16)).bfloat16())[..., :48].float()
        # Self and a distant same-token slot have identical tied-key content logits.
        both = 2 * y.reshape(b, t, 2, 96) - self.cancel * code[:, :, None]
        a, c = both.unbind(2)
        return torch.where(group, c, a), torch.where(group, a, c)
