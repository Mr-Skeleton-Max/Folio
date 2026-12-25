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


def check_exploration(card):
    """Compare all 112 or 160 positions, including holes, sign ties and dense collisions."""
    from train44 import candidates

    from . import address

    setup(card)
    torch.manual_seed(411)
    net = model(False)
    with torch.no_grad():
        q = torch.arange(8192, device="npu")
        for h, layer in enumerate((net.lower, net.upper)):
            for r in (1, 3, 33, 8192):
                ids = torch.arange(8192) % r
                key = torch.randn(r, 288)[ids][None].npu()
                history = torch.randn(r, 96)[ids][None].npu()
                ask = history.clone()
                if r == 1:
                    ask[..., 48:64] = 0.0
                for e in (1, 2):
                    layer.explore = e
                    a = candidates(layer, key, history, ask, q)
                    b = address.Encode.apply(
                        key,
                        history,
                        ask,
                        address.coeff(layer.lo, layer.hi),
                        (e, layer.probe),
                        True,
                    )[2].long()
                    diff = int((a != b).sum())
                    print(
                        json.dumps(
                            {
                                "block": h,
                                "kinds": r,
                                "explore": e,
                                "compared": a.numel(),
                                "diff": diff,
                            }
                        ),
                        flush=True,
                    )
                    assert not diff


def check_rank(card):
    """Check wide confidence gradients, including the partial reduction tile."""
    from .address import LowerRank, _rank
    from .gate import Gate

    setup(card)
    torch.manual_seed(718)

    def var(*shape):
        return (torch.randn(*shape).npu() * 0.1).requires_grad_()

    for width in (112, 160):
        for case in ("full", "random", "tail", "mix"):
            args = [
                var(1, 8192, 4, width),
                var(1, 8192, 3),
                var(3, 3),
                var(1).reshape(()),
            ]
            ids = torch.randint(0, 8192, (1, 8192, width)).float()
            if case == "tail":
                ids[..., :-4] = -1
            elif case == "random":
                ids[torch.rand_like(ids) < 0.3] = -1
            elif case == "mix":
                ids[:, ::2, :] = -1
                ids[:, 1::2, :] = 8
            ids = ids.npu()
            pages, scores = _rank(*args, ids, Gate.apply)[:2]
            actual, confidence = LowerRank.apply(*args, ids)
            grad = torch.randn_like(scores) * (pages >= 0)
            refs = torch.autograd.grad(scores, args, grad)
            cur = torch.autograd.grad(confidence, args, grad)
            errors = [
                float((x - y).norm()) / max(float(x.norm()), 1.0)
                for x, y in zip(refs, cur)
            ]
            same = torch.equal(pages, actual)
            print(
                json.dumps(
                    {
                        "width": width,
                        "case": case,
                        "rel": errors,
                        "same": same,
                        "conf": float((scores - confidence).abs().max()),
                    }
                ),
                flush=True,
            )
            assert max(errors) < 2e-5 and same and torch.equal(scores, confidence)


def check_seams(card):
    """Use exact integer-valued BF16 gradients to expose any misplaced halo."""
    from variants import rows
    from tape53 import linked_ordinal

    from .native import launch, window

    setup(card)
    n = 32768
    rng = torch.Generator().manual_seed(3501)
    x = torch.randint(-8, 9, (1, n + 7, 32), generator=rng).bfloat16()
    a = x.npu().requires_grad_()
    y = window(a, 8)
    assert torch.equal(y.cpu(), x.unfold(1, 8, 1).transpose(2, 3))
    dy = torch.randint(-8, 9, y.shape, generator=rng).bfloat16()
    y.backward(dy.npu())
    dx = torch.zeros_like(x)
    for j in range(8):
        dx[:, j : j + n] += dy[:, :, j]
    assert torch.equal(a.grad.cpu(), dx)
    print(
        json.dumps(
            {"case": "taps", "values": dx.numel(), "halo": 7 * 32, "exact": True}
        ),
        flush=True,
    )

    # Exercise quotas spanning all four query groups and duplicate hits.
    for period in (1, 777, 8192, 32768):
        j = np.arange(n, dtype=np.int32)
        wr = np.stack((j % period, j % min(16384, period), j % min(16384, period)), -1)
        queue = np.zeros(81920 * 49 + 16384 * 17, np.int32)
        ref = np.empty((n, 64), np.int32)
        assert rows()(wr.ctypes.data, queue.ctypes.data, ref.ctypes.data, 0, n) == 0
        # Split at a non-page boundary to exercise the link across calls.
        links = np.zeros(81920 + 16384 + 4 * n, np.int32)
        actual = np.empty_like(ref)
        for start, stop in ((0, 8193), (8193, n)):
            assert (
                linked_ordinal()(
                    wr.ctypes.data,
                    links.ctypes.data,
                    actual[start:].ctypes.data,
                    start,
                    stop - start,
                )
                == 0
            )
        np.testing.assert_array_equal(actual, ref)
        b = torch.from_numpy(wr[:, :2].T.copy()).float().npu()
        q = torch.zeros(n, 8)
        q[:, :3] = torch.from_numpy(np.stack((wr[:, 0], wr[:, 2], j), -1))
        q = q.npu()
        ids = b.new_empty((1, n, 64))
        for step in (4, 3, 2, 1):
            launch("u4_route", (b, q, ids), n, step)
        changes = int(np.count_nonzero(ids[0].cpu().numpy() != ref))
        print(
            json.dumps(
                {
                    "case": "route",
                    "period": period,
                    "slots": ref.size,
                    "changes": changes,
                }
            ),
            flush=True,
        )
        assert not changes


def check_ledger_heads():
    """Cover half-filled work groups, repeated producers and positional scaling."""
    import scatter57
    from .stream_bank import gather

    # Dyadic inputs make these sums exact regardless of atomic arrival order.
    for width in (64, 576, 8256):
        n = width + 201
        idx = torch.arange(64 * width, device="npu", dtype=torch.int32) % n
        idx[::97] = 0
        kv = torch.randint(-8, 9, (n, 512), device="npu").bfloat16()
        right = (
            torch.randint(0, 9, (64, width, 4, 1), device="npu").float() / 8
        ).bfloat16()
        k, v = scatter57.expand_heads(kv, idx, right)
        ref_k, ref_v = gather(kv, idx, width, right)
        for x, ref in ((k, ref_k), (v, ref_v)):
            assert torch.equal(x, ref.view(64, width, 4, 64).transpose(1, 2))
        actual = scatter57.merge_heads(k, v, right, idx, n)
        expected = scatter57.scatter(ref_k, ref_v, right, idx, n)
        assert torch.equal(actual, expected)
        print(
            json.dumps({"case": "ledger_heads", "width": width, "exact": True}),
            flush=True,
        )


def check_direct(card):
    """Check every mask bit including the partial final stripe, then
    compare current and historical code gradients against the packed table.
    """
    from .address import ActiveMatch, StreamRank
    from .native import launch
    from .stream_matrix import ROWS, DirectMatch, FixedRank

    setup(card)
    torch.manual_seed(3501)
    for width, start in ((576, 0), (8192, 32768), (8256, 1015808), (22656, 491520)):
        q = torch.arange(start, start + ROWS, device="npu", dtype=torch.float32).view(
            64, 512, 1
        )
        pos = torch.randint(
            start - 4096, start + ROWS, (64, width), device="npu"
        ).float()
        ends = pos + torch.randint(64, 8192, (64, width), device="npu").float()
        ends[:, ::53] = -1
        ref = (pos[:, None] > q) | (ends[:, None] < q)
        mask = torch.empty_like(ref)
        launch("stream_mask", (pos, ends, mask), width, start)
        assert torch.equal(mask, ref)
        print(
            json.dumps(
                {
                    "case": "visibility",
                    "width": width,
                    "bits": mask.numel(),
                    "exact": True,
                }
            ),
            flush=True,
        )
        del mask, ref
    t = torch.randint(-127, 128, (ROWS * 3, 240), device="npu").float() / 256
    ids = (
        torch.randint(-ROWS, 2 * ROWS, (1, ROWS, 64), device="npu")
        .float()
        .clamp_min(-1)
    )
    ids[:, ::11] = -1
    ids[:, 1::11, :3] = ROWS - 1
    code = t[:ROWS].bfloat16()
    g = torch.zeros_like(t[:ROWS])
    t.requires_grad_()
    ref = ActiveMatch.apply(t, ids)
    cur = DirectMatch.apply(t[ROWS:], ids, (code, g), ROWS)
    assert torch.equal(ref, cur)
    dy = torch.randn_like(ref)
    (a,) = torch.autograd.grad(ref, t, dy)
    (b,) = torch.autograd.grad(cur, t, dy)
    b[:ROWS] = g
    err = float((a - b).norm() / a.norm())
    assert err < 1e-5
    print(
        json.dumps({"case": "absolute", "rel": err, "exact_scores": True}), flush=True
    )
    prior = torch.randn(1, ROWS, 3, device="npu")
    gate = torch.randn(3, 3, device="npu")
    # Force a different selection than the score order.
    slots = torch.tensor([6, 2, 4, -1], device="npu").expand(1, ROWS, -1).clone()
    slots.masked_fill_(ids.gather(-1, slots.clamp_min(0)) < 0, -1)
    args = [v.detach().requires_grad_() for v in (cur, prior, gate, gate[0, 0])]
    x, s, _ = StreamRank.apply(*args, ids, slots)
    y, h, _ = FixedRank.apply(*args, ids, slots)
    dc = torch.randn_like(s) * (x >= 0)
    r = torch.autograd.grad(s, args, dc)
    z = torch.autograd.grad(h, args, dc)
    err = max(float((a - b).norm() / a.norm().clamp_min(1)) for a, b in zip(r, z))
    assert torch.equal(x, y) and torch.equal(s, h) and err < 2e-5
    print(
        json.dumps({"case": "fixed", "rel": err, "exact_confidence": True}), flush=True
    )


def check_carry(card):
    """Use independent cotangents for the local read and the next tile."""
    from .state import Carried
    from .stream_matrix import ROWS, Inclusive

    setup(card)
    torch.manual_seed(432)
    n = ROWS
    for heads in (1, 4):
        for period in (1, 33, 1025, n):
            same = (torch.arange(n) % period != 0).float().npu()[:, None, None]
            shape = (1, 4, 1) if heads == 4 else (n, 1, 1)
            rate = (torch.rand(shape) * 0.2 + 0.01).npu().requires_grad_()
            v = torch.randn(n, 96).npu().requires_grad_()
            init = (torch.randn(n, heads, 96).npu() * (1 - same)).requires_grad_()
            a = 1 - rate
            y = Inclusive.apply(a * same, rate * v[:, None] + a * init)
            m = F.pad(y[:-1], (0, 0, 0, 0, 1, 0)) * same + init
            grads = torch.randn_like(y), torch.randn_like(y)
            inputs = v, rate, init
            ref = torch.autograd.grad((m, y), inputs, grads)
            out = Carried.apply(v, rate, same, init)
            got = torch.autograd.grad(out, inputs, grads)
            errors = [
                float((x - z).norm() / x.norm().clamp_min(1e-9))
                for x, z in zip((m, y, *ref), (*out, *got), strict=True)
            ]
            print(json.dumps({"h": heads, "period": period, "rel": errors}), flush=True)
            assert max(errors) < 1e-4


if __name__ == "__main__":
    if sys.argv[2] == "carry":
        check_carry(int(sys.argv[1]))
        sys.exit(0)
    if sys.argv[2] == "direct":
        check_direct(int(sys.argv[1]))
        check_ledger_heads()
        sys.exit(0)
    if sys.argv[2] == "seams":
        check_seams(int(sys.argv[1]))
        sys.exit(0)
    if sys.argv[2] == "rank":
        check_rank(int(sys.argv[1]))
        sys.exit(0)
    if sys.argv[2] == "exploration":
        check_exploration(int(sys.argv[1]))
        sys.exit(0)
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
