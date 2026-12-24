"""Insert isolated reoccurrences after the update. Same filler for both answers and both courses."""

import numpy as np
from data25 import events


def batch27(books, seed, t, b, n, depth, flip=False, gap=None):
    gap = gap or 3 * t // 8
    rng = np.random.default_rng(seed)
    x, q, p, o, u = events(books, rng, t, b, n, gap, flip)
    start = t - 8 * n - gap
    # Reserve separate bands for the overwrites. No answer-dependent RNG or ordering.
    slots = 4 if gap >= 380 else 2
    slots = max(depth, slots)
    assert gap >= 380 or depth <= 2
    rows = np.arange(b)[:, None]
    h = x[rows, u]
    marks = []
    for offset in np.linspace(65, gap - 66 - n, slots, dtype=int):
        marks.append(start + offset + rng.random((b, n)).argsort(1))
    marks = np.stack(marks, axis=-1)
    choices = np.stack((np.minimum(p, o), np.maximum(p, o)), axis=-1)
    tokens = x[
        rows[:, :, None, None], choices[:, :, :, None] - 15 + np.arange(7)
    ].reshape(b, -1)
    for i in range(b):
        where = np.setdiff1d(np.arange(start, start + gap - 65), marks[i])
        z = np.tile(tokens[i], 2)
        x[i, rng.choice(where, len(z), replace=False)] = z
    for k in range(depth):
        x[rows, marks[:, :, k]] = h
    return x, q, p, o, u, marks[:, :, :depth]
