"""Full-gradient and read-address comparison at equal weights, no optimizer drift."""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from stack import setup

from .bench import model
from .resident import objective


def check(card, full):
    setup(card)
    net = model(full)
    data = np.fromfile("block60/data/train00.bin", dtype="<u2").reshape(-1, 8192)
    rows = torch.from_numpy(data[:4].astype(np.int64))

    def run(row, fast):
        net.zero_grad(set_to_none=True)
        loss = objective(net, full, fast)
        if not full:
            select = net.upper.locate35

            def observe(*args):
                chosen, confidence = select(*args)
                net.checked_upper = chosen.detach()
                return chosen, confidence

            net.upper.locate35 = observe
        z = loss(row)
        if not full:
            net.upper.locate35 = select
        z.backward()
        g = torch.cat(
            [p.grad.flatten() for p in net.parameters() if p.grad is not None]
        )
        return (
            z.item(),
            g,
            None
            if full
            else torch.cat([net.lower_ids, net.checked_upper], 1).detach().clone(),
        )

    for i, row in enumerate(rows):
        a, g0, address = run(row, False)
        b, g1, other = run(row, True)
        cosine = F.cosine_similarity(g0, g1, dim=0).item()
        rel = ((g1 - g0).norm() / g0.norm()).item()
        changes = 0 if full else (address != other).sum().item()
        print(
            json.dumps(
                {
                    "full": full,
                    "row": i,
                    "baseline": a,
                    "fast": b,
                    "cosine": cosine,
                    "rel": rel,
                    "slot_changes": changes,
                }
            )
        )
        assert abs(a - b) < 0.001 and cosine > 0.999 and rel < 0.03 and changes == 0


if __name__ == "__main__":
    check(int(sys.argv[1]), sys.argv[2] == "full")
