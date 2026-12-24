"""Common checkpoint. Evaluate arbitrary positions in the last causal tile."""

import hashlib, time, sys, json
import numpy as np
from common63 import load, lengths
from test61 import (
    Tiered,
    training_head,
    overlap,
    storage54,
    ooc53,
    F,
    torch,
    sha,
    emit,
    Path,
)
from lm60 import packed, data
from data35 import sample


def answer(net, x, queries):
    chunk = min(len(x), 16384)
    ids = torch.from_numpy(np.ascontiguousarray(x, dtype=np.int64))
    tape = Tiered(ids, chunk, len(ids))
    net.train()
    with (
        training_head(net, True),
        overlap.execute(),
        storage54.compact(net, "cmt"),
        torch.no_grad(),
    ):
        net.eval()
        for s in range(0, len(x), chunk):
            ooc53.begin(tape, s, False)
            raw = ids[s : s + chunk].npu()[None]
            tape.block = 0
            bridge, skip = ooc53.block(tape, net.lower, raw)
            tape.block = 1
            with torch.set_grad_enabled(s + chunk == len(x)):
                hidden = ooc53.block(tape, net.upper, raw, bridge, skip)
            torch.npu.synchronize()
        assert min(queries) >= s and max(queries) < len(x)
        v = net.upper.net.embed.weight
        w = torch.cat(
            [0.16 * F.normalize(v[:, :64].float(), dim=-1), v[:, 64:]], -1
        ).bfloat16()
        q = queries - s
        h = hidden[0].index_select(0, torch.from_numpy(q).npu())
        pred = F.linear(h, w).float().argmax(-1).cpu().numpy()
        pages = tape.routes[1, s][0, q]
        return pred, pages


def coverage(pages, queries, positions):
    valid = (pages >= 0)[:, :, None] & (
        positions[:, None, :] < queries[:, None, None] - 64
    )
    return (valid & ((pages[:, :, None] + 1) // 4 == positions[:, None, :] // 4)).any(1)


def growth(net, books):
    old = json.loads(Path("block63/historical.json").read_text())
    x = books[: 2**20].astype(np.int64)
    for power in range(13, 21):
        t = 2**power
        rng = np.random.default_rng(373900 + power)
        positions = t // 4 + rng.permutation(24) * 64 + rng.integers(0, 10, 24)
        design = [(w, k) for w in (6, 10, 14, 20) for k in (8, 12, 16, 20, 24, 32)]
        examples = []
        for j, idx in enumerate(rng.permutation(24)):
            w, k = design[idx]
            b = int(positions[j])
            a = t - 1536 + j * 64 + int(rng.integers(0, 65 - w - k))
            x[a : a + w + k] = books[b : b + w + k]
            examples.append((w, k, b, a))
        d = sha(x[:t].data)
        assert d == old[str(t)], (d, t)
        q = np.concatenate(
            [np.arange(a + w - 1, a + w + k - 1) for w, k, b, a in examples]
        )
        src = np.concatenate([np.arange(b + w, b + w + k) for w, k, b, a in examples])
        assert np.array_equal(x[q + 1], x[src])
        pred, pages = answer(net, x[:t], q)
        ok = pred == x[src]
        hits = coverage(pages, q, src[:, None])[:, 0]
        rows = []
        i = 0
        for w, k, b, a in examples:
            sl = slice(i, i + k)
            rows.append(
                dict(
                    width=w,
                    size=k,
                    gap=a - b,
                    src=b,
                    first=int(ok[i]),
                    right=int(ok[sl].sum()),
                    exact=int(ok[sl].all()),
                    page=int(hits[sl].sum()),
                    wrong_with_page=int((hits[sl] & ~ok[sl]).sum()),
                )
            )
            i += k
        emit(
            growth=t // 1024,
            digest=d,
            exact=sum(r["exact"] for r in rows),
            first=sum(r["first"] for r in rows),
            hits=int(hits.sum()),
            tokens=len(q),
            rows=rows,
        )


def fixed(net, bg, row, kind):
    docs = packed("test.bin", json.loads((data / "manifest.json").read_text()))
    c, views = {"copy": (64, 1), "many": (5, 4), "update": (2, 2)}[kind]
    seed = 835102 + row * (1000 if kind == "copy" else 100) + 10 + c
    # All versions for a book share the same background and the same endpoints.
    offset = row * 524288
    for k in lengths:
        extra = (k - 8) * 1024
        bits = []
        reads = []
        choices = []
        sigs = []
        exact = []
        native = []
        for flip in range(views):
            x, q, y, p = sample(
                docs,
                np.random.default_rng(seed),
                8192,
                1,
                kind,
                "held",
                flip,
                count=c,
                row=[row],
                noise=row % 4,
            )
            x = x[0]
            y = y[0]
            p = p[0]
            cut = int(p.max() + 1 if kind == "copy" else q.min() - 48)
            assert p.max() < cut <= q.min() - 13
            if kind == "copy":
                assert np.array_equal(y, x[q + 1])
            sigs.append(sha(x.data) + sha(q.data) + sha(y.data) + sha(p.data))
            stream = np.concatenate([x[:cut], bg[offset : offset + extra], x[cut:]])
            qq = q + extra
            assert len(stream) == k * 1024 and np.array_equal(stream[p], x[p])
            pred, pages = answer(net, stream, qq)
            if k == 8:
                with torch.no_grad():
                    ref = (
                        net(torch.from_numpy(x[None]), torch.from_numpy(q))[0][0]
                        .argmax(-1)
                        .cpu()
                        .numpy()
                    )
                native.append(ref == y)
                exact.append(int((pred == ref).sum()))
            bits.append(pred == y)
            reads.append(coverage(pages, qq, p).sum(-1))
            choices.append(pred)
        ok = np.logical_and.reduce(bits)
        same = sha("".join(sigs).encode())
        r = dict(
            kind=kind,
            row=row,
            k=k,
            views=views,
            question=same,
            background=sha(bg[offset : offset + extra].data),
            gap_min=int((qq[:, None] - p).min()),
            gap_max=int((qq[:, None] - p).max()),
            read_hist=np.bincount(
                np.array(reads).flatten(), minlength=p.shape[1] + 1
            ).tolist(),
            single=int(np.sum(bits)),
            total=len(q) * views,
        )
        if native:
            refok = np.logical_and.reduce(native)
            r.update(
                agree=sum(exact),
                native_exact=int(
                    refok.reshape(-1, 64).all(-1).sum()
                    if kind == "copy"
                    else refok.sum()
                ),
            )
        if kind == "copy":
            a = ok.reshape(-1, 64)
            r.update(
                n=len(a),
                exact=int(a.all(1).sum()),
                first=int(a[:, 0].sum()),
                wrong_with_page=int((~ok & (reads[0] > 0)).sum()),
            )
        else:
            r.update(n=len(ok), exact=int(ok.sum()))
            if kind == "update":
                r["switch"] = int((choices[0] != choices[1]).sum())
        emit(**r)


if __name__ == "__main__":
    net = load(sys.argv[1])
    start = time.time()
    books = np.memmap("../nightbooks.bin", mode="r", dtype="<u2")
    emit(bank=sha(books.data), jobs=sys.argv[2:])
    for job in sys.argv[2:]:
        if job == "growth":
            growth(net, books)
        else:
            fixed(net, books, int(job[-1]), job[:-1])
        emit(finished=job, elapsed=round(time.time() - start, 2))
    emit(done=sys.argv[2:])
