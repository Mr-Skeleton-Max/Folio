"""The batch and disk implementations share all address and page decisions."""

import numpy as np

R = 16
TABLES = 4
PAGE = 4
SCALE = 256


# Fixed modular projection of the learned quantized vector. Deterministic across
# online and batch paths. There is no token data in either input.
_COEFF = np.random.default_rng(3301).integers(0, 65536, 96, dtype=np.int32)


# A fixed address budget. Shift room to the content table without adding any pages.
WIDE = (196608, 32768, 16384, 16384)
OFFSETS = (0, 196608, 229376, 245760)
assert sum(WIDE) == 4 * 65536 and tuple(np.cumsum((0,) + WIDE[:-1])) == OFFSETS


def encode(local, state, balanced=False):
    # Both arrays are normalized continuous projections, never token ids.
    a = np.concatenate(
        (
            local[..., :32],
            local[..., 32:48] + 0.125 * state[..., 32:48],
            state[..., 48:64],
        ),
        -1,
    )
    result = np.packbits(a >= 0, axis=-1, bitorder="little").view("<u2")
    if balanced:
        projection = (quant(local) * _COEFF).sum(-1, dtype=np.int32)
        if balanced == "wide":
            result = result.astype(np.int32)
            result[..., 0] = projection % WIDE[0]
            result[..., 1:] &= np.array(WIDE[1:], dtype=np.int32) - 1
        else:
            result[..., 0] = projection & 65535
    return result


def quant(x):
    return np.rint(x * SCALE).clip(-127, 127).astype(np.int8)


def predecessors(writes, reads, q):
    """Index j proposes the value at j+1. j+1 must be strictly below q-64."""
    b, t, _ = writes.shape
    base = np.arange(b * TABLES, dtype=np.int64).reshape(b, 1, TABLES) << 18
    stride = t + 1
    keys = ((writes + base) * stride + np.arange(t)[None, :, None]).reshape(-1)
    keys.sort()
    group = reads + base
    ends = np.searchsorted(keys, group * stride + np.maximum(q - 65, 0)[None, :, None])
    pos = ends[..., None] - np.arange(1, R + 1)
    values = keys[pos.clip(min=0)]
    return np.where(
        (pos >= 0) & (values // stride == group[..., None]), values % stride, -1
    )


def unique(ids):
    x = np.sort(ids.reshape(*ids.shape[:2], -1), axis=-1)[..., ::-1].copy()
    x[..., 1:] = np.where(x[..., 1:] == x[..., :-1], -1, x[..., 1:])
    return x


def choose(ids, score):
    # Sorting is stable: most recent wins exact ties. Avoid counting the same page twice.
    order = np.argsort(-score, axis=-1, kind="stable")
    pages = (np.take_along_axis(ids, order, -1) + 1) // PAGE
    chosen = []
    valid = np.take_along_axis(ids, order, -1) >= 0
    for _ in range(4):
        i = valid.argmax(-1)[..., None]
        chosen.append(
            np.where(valid.any(-1, keepdims=True), np.take_along_axis(order, i, -1), -1)
        )
        valid &= pages != np.take_along_axis(pages, i, -1)
    return np.concatenate(chosen, -1)


def scores(loc, hist, query, ask):
    # Integer comparisons keep disk and resident ranking identical.
    return 4 * (loc.astype(np.int32) * query[..., None, :]).sum(-1, dtype=np.int32) + (
        hist.astype(np.int32) * ask[..., None, :]
    ).sum(-1, dtype=np.int32)


def oracle(writes, reads, q):
    from collections import deque, defaultdict

    out = np.full((*reads.shape, R), -1, dtype=np.int64)
    for b, row in enumerate(writes):
        rings = defaultdict(lambda: deque(maxlen=R))
        j = 0
        for m, t in enumerate(q):
            while j < t - 65:
                for i, a in enumerate(row[j]):
                    rings[i, a].appendleft(j)
                j += 1
            for i, a in enumerate(reads[b, m]):
                r = rings[i, a]
                out[b, m, i, : len(r)] = r
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(33)
    for size in (1, 3, 65536, WIDE[0]):
        data = rng.integers(0, size, (3, 512, 4), dtype=np.int32)
        q = np.array([7, 64, 65, 66, 130, 257, 511])
        reads = data[:, q].copy()
        reads[:, -1] = data[:, 445]
        p = predecessors(data, reads, q)
        assert np.array_equal(p, oracle(data, reads, q))
        ids = unique(p)
        ix = choose(ids, np.zeros_like(ids))
        for b, m in np.ndindex(ix.shape[:2]):
            sel = ids[b, m, ix[b, m][ix[b, m] >= 0]]
            assert len(set((sel + 1) // 4)) == len(sel) and np.all(sel + 1 < q[m] - 64)
    print("pass: causal boundary, batch isolation, ring overflow, page deduplication")
