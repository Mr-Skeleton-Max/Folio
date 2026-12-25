"""Full-gradient and read-address comparison at equal weights, no optimizer drift."""

import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from stack import setup

from .bench import model
from .resident import objective


def check(card, full, deep=False, count=4, explore=0, stress=False, tiled=False):
    setup(card)
    net = model(full)
    data = np.fromfile("block60/data/train00.bin", dtype="<u2").reshape(-1, 8192)
    rows = torch.from_numpy(data[:count].astype(np.int64))

    if count < 1 or count > len(data) or explore not in (0, 1, 2):
        raise ValueError("invalid row count or exploration level")
    net.explore = explore
    if stress:
        pos = torch.arange(8192)
        rows = torch.stack(
            [
                pos * 0 + 17,
                pos % 4,
                pos % 65,
                pos % 127,
                pos,
                torch.randint(
                    32000, (8192,), generator=torch.Generator().manual_seed(222)
                ),
            ]
        )

    def run(row, fast):
        net.zero_grad(set_to_none=True)
        loss = objective(net, full, fast, deep=deep and fast, tiled=tiled and fast)
        if not full:
            select = net.upper.locate35

            def observe(*args):
                chosen, confidence = select(*args)
                net.checked_upper = chosen.detach()
                return chosen, confidence

            net.upper.locate35 = observe
        try:
            z = loss(row)
        finally:
            if not full:
                net.upper.locate35 = select
        if not full and (deep or tiled) and fast:
            net.checked_upper = net.upper_ids
        z.backward()
        params = {
            name: p.grad for name, p in net.named_parameters() if p.grad is not None
        }
        g = torch.cat([v.flatten() for v in params.values()])
        return (
            tuple(params),
            z.item(),
            g,
            None
            if full
            else torch.cat([net.lower_ids, net.checked_upper], 1).detach().clone(),
        )

    for i, row in enumerate(rows):
        names0, a, g0, address = run(row, False)
        names1, b, g1, other = run(row, True)
        assert names0 == names1
        cosine = F.cosine_similarity(g0, g1, dim=0).item()
        rel = ((g1 - g0).norm() / g0.norm()).item()
        changes = 0 if full else (address != other).sum().item()
        print(
            json.dumps(
                {
                    "full": full,
                    "deep": deep,
                    "tiled": tiled,
                    "row": i,
                    "explore": explore,
                    "stress": stress,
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
    check(
        int(sys.argv[1]),
        sys.argv[2] == "full",
        len(sys.argv) > 3 and sys.argv[3] == "deep",
        int(sys.argv[4]) if len(sys.argv) > 4 else 4,
        int(sys.argv[5]) if len(sys.argv) > 5 else 0,
        len(sys.argv) > 6 and sys.argv[6] == "stress",
        len(sys.argv) > 3 and sys.argv[3] == "tiled",
    )
