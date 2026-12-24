"""Variable-length tasks. Positions are produced for evaluation only."""

import numpy as np


def sample(
    books,
    rng,
    t,
    b,
    task,
    split="train",
    flip=0,
    span=None,
    count=None,
    noise=None,
    row=None,
    single=False,
):
    # Views with the same seed have identical lengths and positions.
    if row is None:
        row = rng.integers(len(books), size=(b, 1))
    else:
        row = np.asarray(row).reshape(b, 1)
    body = books[row, rng.integers(8193 - t, size=(b, 1)) + np.arange(t)].astype(
        np.int64
    )
    if task == "lm":
        q = np.sort(rng.choice(t - 9, min(768 // b, t - 9), replace=False)) + 7
        return body, q, body[:, q + 1], None
    lens = {
        "train": [5, 6, 7, 8, 9, 11, 12, 13, 15, 16],
        "held": [10, 14],
        "long": [17, 19, 21, 23],
    }[split]
    if task == "copy":
        n = 1 if single else max(1, t // 512)
        lengths = rng.choice(lens, n) if span is None else np.full(n, span)
        k = int(count or rng.choice([6, 8, 12, 16, 20, 24, 32, 40, 48]))
        stop = t - int(lengths.sum()) - n * (k + 3)
        starts = np.arange(n) * ((stop - 80) // n) + rng.integers(
            0, (stop - 80) // n - int(lengths.max()) - k + 1, (b, n)
        )
        order = rng.random((b, n)).argsort(1)
        starts = np.take_along_axis(starts, order, 1)
        qs = []
        pos = []
        rows = np.arange(b)[:, None]
        for i, w in enumerate(lengths):
            p = starts[:, i, None] + w
            if split == "train" and rng.random() < 0.25:
                body[rows, p + np.arange(k)] = rng.integers(3, 32000, (b, k))
            stop += int(rng.integers(0, 4))
            body[:, stop : stop + w + k] = body[rows, p + np.arange(-w, k)]
            qs.extend(stop + w - 1 + np.arange(k))
            pos.append(p + np.arange(k))
            stop += w + k
        p = np.concatenate(pos, axis=1)
        return body, np.array(qs), np.take_along_axis(body, p, 1), p[..., None]
    change = task == "update"
    c = 2 if change else int(count or rng.choice([3, 4, 5]))
    m = (
        int(noise if noise is not None else rng.choice([0, 0, 0, 1, 2, 3]))
        if change
        else 0
    )
    wmax = max(lens) if span is None else span
    # Random disjoint source slots, update placements and answer locations.
    stride = wmax + 15
    n = min(32, max(1, (t - 144) // (stride * (c + 1) + 16 * (m + 1))))
    if single:
        n = 1
    width = rng.choice(lens, n) if span is None else np.full(n, span)
    q = t - 1 - np.arange(n)[::-1] * stride - rng.integers(0, 10, n)
    end = int(q[0] - wmax - 72)
    early = int(rng.integers(n * c * stride, end - 16 * n * (m + 1) + 1))

    def slots(start, stop, size, minimum):
        step = (stop - start) // size
        x = (
            start
            + np.arange(size) * step
            + rng.integers(0, step - minimum + 1, (b, size))
        )
        return np.take_along_axis(x, rng.random((b, size)).argsort(1), 1)

    src = slots(0, early, n * c, stride).reshape(b, n, c)
    u = slots(early, end, n, 16 * (m + 1))
    rows = np.arange(b)
    words = rng.integers(3, 32000, (b, n, wmax))
    answers = rng.integers(3, 32000, (b, n, 2))
    answers[:, :, 1] = (
        3 + (answers[:, :, 0] - 3 + rng.integers(1, 31997, (b, n))) % 31997
    )
    side = rng.integers(2, size=(b, n))
    p = src + width[None, :, None] + 12
    gold = np.empty((b, n), dtype=np.int64)
    for j, w in enumerate(width):
        cue = words[:, j, :w]
        body[:, q[j] - w + 1 : q[j] + 1] = cue
        a = p[:, j, :]
        body[rows[:, None, None], a[:, :, None] + np.arange(-w, 0)] = cue[:, None]
        if change:
            length = int(rng.integers(4, 13))
            prev = rng.integers(3, 32000, (b, 2, length))
            body[rows[:, None, None], a[:, :, None] - w + np.arange(-length, 0)] = prev
            body[rows[:, None], a] = answers[:, j]
            which = side[:, j] ^ int(flip)
            z = u[:, j] + 12
            body[rows[:, None], z[:, None] + np.arange(-length, 0)] = prev[rows, which]
            body[rows, z] = cue[:, 0]
            for r in range(m):
                zz = z + 16 * (r + 1)
                body[rows[:, None], zz[:, None] + np.arange(-length, 0)] = rng.integers(
                    3, 32000, (b, length)
                )
                body[rows, zz] = cue[:, 0]
            gold[:, j] = answers[rows, j, which]
        else:
            # For four sources, make two supporters, two distinct alternatives.
            # A single changed vote reverses the unique plurality.
            votes = np.zeros((b, c), dtype=np.int64)
            votes[:, : c // 2 + 1] = 1
            if c == 4:
                votes[:, 2] = 0
            if flip:
                votes[:, (int(flip) - 1) % (2 if c == 4 else c // 2 + 1)] = 0
            vals = answers[rows[:, None], j, votes]
            if c == 4:
                extra = (
                    3
                    + (
                        answers[:, j, 0]
                        - 3
                        + 1
                        + (answers[:, j, 1] == 3 + (answers[:, j, 0] - 2) % 31997)
                    )
                    % 31997
                )
                vals[:, 3] = extra
            body[rows[:, None], a] = vals
            gold[:, j] = answers[:, j, 1 - int(bool(flip))]
    return body, q, gold, p
