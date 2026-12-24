"""Paired version updates. No markers or source positions are sent to the network."""

import numpy as np


def events(books, rng, t, b, n, gap=0, flip=False, decoys=0):
    # Two 15-token phrases share eight trailing tokens. Replay one prefix
    # through its first shared token, then ask for its continuation using the shared suffix.
    off = t - 8 * n
    anchor = off - gap - 8 * (n + decoys)
    assert anchor >= 48 * n + 72, (t, n, gap, anchor)
    body = (
        books[rng.integers(len(books), size=(b, (t + 8191) // 8192))]
        .reshape(b, -1)[:, :t]
        .astype(np.int64)
        .copy()
    )
    q = off + np.arange(n) * 8 + 7
    # Uniform ordinary vocabulary for the two candidate fragments. Random unmarked slots.
    m = n + decoys
    slots = (np.arange(2 * n) * ((anchor - 64) // (2 * n)))[None] + rng.integers(
        0, (anchor - 64) // (2 * n) - 16 + 1, (b, 2 * n)
    )
    slots = np.take_along_axis(
        slots, rng.random((b, 2 * n)).argsort(1), axis=1
    ).reshape(b, n, 2)
    cue = rng.integers(3, 32000, (b, m, 8))
    prefix = rng.integers(3, 32000, (b, m, 2, 7))
    answer = rng.integers(3, 32000, (b, n, 2))
    answer[:, :, 1] = 3 + (answer[:, :, 0] - 3 + rng.integers(1, 31997, (b, n))) % 31997
    bit = rng.integers(2, size=(b, m))
    if flip:
        bit[:, :n] = 1 - bit[:, :n]
    rows = np.arange(b)[:, None]
    for side in [0, 1]:
        p = slots[:, :, side]
        body[rows[:, :, None], p[:, :, None] + np.arange(7)] = prefix[:, :n, side]
        body[rows[:, :, None], p[:, :, None] + 7 + np.arange(8)] = cue[:, :n]
        body[rows, p + 15] = answer[:, :, side]
    order = rng.random((b, m)).argsort(1)
    update = anchor + 8 * order
    pfx = prefix[rows, np.arange(m), bit]
    body[rows[:, :, None], update[:, :, None] + np.arange(7)] = pfx
    body[rows, update + 7] = cue[:, :, 0]
    body[:, off:] = cue[:, :n].reshape(b, -1)
    pos = slots[rows, np.arange(n), bit[:, :n]] + 15
    other = slots[rows, np.arange(n), 1 - bit[:, :n]] + 15
    return body, q, pos, other, update[:, :n] + 7


def copies(books, rng, t, b, n, k=16):
    off = t - (15 + k) * n
    body = (
        books[rng.integers(len(books), size=(b, (t + 8191) // 8192))]
        .reshape(b, -1)[:, :t]
        .astype(np.int64)
        .copy()
    )
    p = rng.integers(0, off - 96 - k, (b, n))
    # Train a fraction of the answers as high-entropy payloads without changing the cues.
    if rng.random() < 0.25:
        body[np.arange(b)[:, None, None], p[:, :, None] + 15 + np.arange(k)] = (
            rng.integers(3, 32000, (b, n, k))
        )
    body[:, off:] = body[
        np.arange(b)[:, None, None], p[:, :, None] + np.arange(15 + k)
    ].reshape(b, -1)
    q = (off + (15 + k) * np.arange(n)[:, None] + 14 + np.arange(k)).flatten()
    pos = (p[:, :, None] + 15 + np.arange(k)).reshape(b, -1)
    return body, q, pos, None, None
