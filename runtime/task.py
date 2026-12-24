"""Unmarked retrieval: choose a source after sampling the entire natural passage."""

import numpy as np


def corpus(split):
    return np.fromfile(split + ".bin", np.uint16).reshape(-1, 8192)


def draw(data, rng, b, t, nq=1):
    span = 16 * nq
    size = t - span
    row = rng.integers(len(data), size=b)
    offset = rng.integers(data.shape[1] - size + 1, size=(b, 1))
    body = data[row[:, None], offset + np.arange(size)]
    src = rng.integers(16, size, size=(b, nq))
    # Mix one near query with arbitrary sources on long packed examples.
    if nq > 1:
        src[:, 0] = size - rng.integers(1, min(110, size - 16) + 1, size=b)
        rng.permuted(src, axis=1, out=src)
    cue = body[np.arange(b)[:, None, None], src[:, :, None] + np.arange(-16, 0)]
    y = body[np.arange(b)[:, None], src]
    ids = np.concatenate((body, cue.reshape(b, -1)), 1)
    return ids.astype(np.int64), y.astype(np.int64), src


def swapped(data, t, seed=6602, per_block=2, radius=768, shared=1):
    """Two source prefixes ending alike. Exchange the following 32 tokens, in both directions."""
    rng = np.random.default_rng(seed)
    size = t - 16
    for block, row in enumerate(data):
        for rep in range(per_block):
            start = rng.integers(len(row) - size + 1)
            body = row[start : start + size]
            pool = {}
            # Both exchanged spans must be strictly outside the entire SWA receptive field.
            for pos in rng.permutation(np.arange(16, t - radius - 32)):
                key = body[pos - shared : pos].tobytes()
                prev = pool.setdefault(key, [])
                cand = next((p for p in prev if abs(pos - p) >= 64 and body[p] != body[pos]), None)
                if cand is None:
                    prev.append(pos)
                    continue
                a, b = int(cand), int(pos)
                other = body.copy()
                other[a : a + 32] = body[b : b + 32]
                other[b : b + 32] = body[a : a + 32]
                for p, q in ((a, b), (b, a)):
                    cue = body[p - 16 : p]
                    if any(x.tobytes().count(cue.tobytes()) != 1 for x in (body, other)):
                        break
                else:
                    for p, q in ((a, b), (b, a)):
                        for alt, x in enumerate((body, other)):
                            ids = np.concatenate((x, body[p - 16 : p])).astype(np.int64)
                            yield (
                                ids,
                                dict(
                                    block=block,
                                    rep=rep,
                                    src=p,
                                    alt=alt,
                                    y=int(x[p]),
                                    foil=int(x[q]),
                                    live=bool(x[p] not in ids[p + 1 : -1]),
                                    distance=t - 1 - p,
                                ),
                            )
                    break
            else:
                if shared == 1:
                    raise ValueError(("no matched pair", t, block))
