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


def check_candidates(card):
    """Check empty and repeated slots separately from the PG19 panel."""
    from match53 import Match

    from .address import ActiveMatch, FusedLowerRank, LowerRank

    setup(card)
    torch.manual_seed(3501)
    codes = torch.randn(16384, 240, device="npu", requires_grad=True)
    grad = torch.randn(1, 8192, 4, 64, device="npu")
    base = torch.randint(0, 8192, (1, 8192, 64), device="npu").float()
    prior = torch.randn(1, 8192, 3, device="npu")
    gate = torch.randn(3, 3, device="npu")
    for case in ("empty", "last", "holes", "full", "repeated", "first"):
        ids = base.clone()
        if case == "empty":
            ids.fill_(-1)
        elif case == "last":
            ids[..., :63] = -1
        elif case == "holes":
            ids[..., ::2] = -1
        elif case == "repeated":
            ids[:] = torch.arange(8192, device="npu")[None, :, None] % 128
        elif case == "first":
            ids[..., 1:] = -1
        original = Match.apply(codes, ids, True)
        actual = ActiveMatch.apply(codes, ids)
        g = torch.autograd.grad(original, codes, grad)[0]
        h = torch.autograd.grad(actual, codes, grad)[0]
        diff = float((g - h).norm()) / max(1, float(g.norm()))
        # Only the shared table sees nondeterministic atomic addition order.
        assert (
            torch.equal(original, actual)
            and torch.equal(g[8192:], h[8192:])
            and diff < 1e-5
        )
        args = (original.detach() / 16, prior, gate, gate[0, 0], ids)
        a, b = LowerRank.apply(*args)
        c, d = FusedLowerRank.apply(*args)
        assert torch.equal(a, c) and torch.equal(b, d)
        print(
            json.dumps(
                {
                    "case": case,
                    "gradient_error": diff,
                    "exact_scores": True,
                    "exact_slots": True,
                    "exact_confidence": True,
                }
            )
        )


if __name__ == "__main__":
    if sys.argv[2] == "candidates":
        check_candidates(int(sys.argv[1]))
        sys.exit(0)
    check(
        int(sys.argv[1]),
        sys.argv[2] == "full",
        len(sys.argv) > 3 and sys.argv[3] == "deep",
        int(sys.argv[4]) if len(sys.argv) > 4 else 4,
        int(sys.argv[5]) if len(sys.argv) > 5 else 0,
        len(sys.argv) > 6 and sys.argv[6] == "stress",
        len(sys.argv) > 3 and sys.argv[3] == "tiled",
    )
