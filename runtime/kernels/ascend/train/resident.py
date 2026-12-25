"""8k LM training on Ascend, using the paper's two mixed model definitions."""

import engine53
import full74
import head54
import torch
from flash74 import Fused as FullLayout

from .ce import Fused
from .gate import Gate


def objective(net, full=False, optimized=True):
    """Configure one model. Inputs are contiguous CPU int64 sequences of 8192 tokens."""
    tile = 2048 if optimized else 512
    head = Fused if optimized else head54.Tiled
    if full:
        layout = FullLayout(8192, 8192)
        return lambda x: full74.objective(net, x, layout, False, head, tile)
    engine53.accelerate(net)
    net.train_head = head
    net.lower.fast_gate = net.upper.fast_gate = Gate.apply if optimized else None

    q = torch.arange(8191)
    return lambda x: engine53.loss(net, x[None], q, x[1:], tile)
