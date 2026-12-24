import serve, numpy as np


def probes(e, x):
    k = 128
    end = k * 1024
    offsets = np.random.default_rng(77165 + k).permutation(16)
    answers = []
    for j, offset in enumerate(offsets):
        p = end // 4 + int(offset) * 104
        w = [6, 10, 14, 20][j % 4]
        size = [8, 16, 32, 64][j // 4]
        g = e.t
        e.prefill(x[g : g + 128 - w - size])
        e.prefill(x[p : p + w - 1])
        tok = int(x[p + w - 1])
        out = []
        for _ in range(size):
            tok = int(e.step([tok])[0].argmax(-1).item())
            out.append(tok)
        e.step([tok])
        gold = x[p + w : p + w + size]
        assert e.t == g + 128
        answers.append(
            dict(
                src=p,
                w=w,
                n=size,
                first=int(out[0] == gold[0]),
                right=int((out == gold).sum()),
                exact=int(np.array_equal(out, gold)),
                pred=out,
                gold=gold.tolist(),
            )
        )
    serve.flush(e)
    assert e.t == end
    return answers
