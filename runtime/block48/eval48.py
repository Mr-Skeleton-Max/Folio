"""Evaluation with exactly the Block35 test set plus held-out routing interventions."""

import sys, hashlib, json
from pathlib import Path
import numpy as np
import torch
import eval35
from stack import setup
from task import corpus
from replay import log
from data35 import sample
from model48 import Stack48


def load(root, tag, label):
    records = [
        json.loads(l)
        for l in (root / f"{tag}-sparse.log").read_text().splitlines()
        if l.startswith("{")
    ]
    name = f"{tag}-sparse-{label}.pt"
    rec = [r for r in records if r.get("saved") == name][-1]
    path = root / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha"]
    if label == "final":
        assert records[-1].get("done") == tag
    model = Stack48(tag)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    log(
        loaded=tag,
        sha=rec["sha"],
        step=rec["step"],
        params=sum(p.numel() for p in model.parameters()),
    )
    return model.eval().npu().activate()


class Adapter:
    def __init__(self, model):
        self.model = model

    def __call__(self, *args):
        res = self.model(*args)
        self.candidates = self.model.candidates.cpu().numpy()
        return res


def limited(route, n):
    def truncate(*args):
        ids, conf = route(*args)
        ids[..., n:] = -1
        return ids, conf

    return truncate


def pages(ids):
    return np.where(ids >= 0, (ids + 1) // 4, -1)


def measure(net, x, q, p, y, tag):
    a, b = net.lower, net.upper
    first, last = a.locate35, b.locate35
    tokens, idx = map(torch.from_numpy, (x, q))
    preds = {}
    selected = {}
    # Preserve the full run's upper route so it can be replayed without the first read.
    frozen = []

    def capture(*args):
        out = last(*args)
        frozen.append(out)
        return out

    try:
        for mode in (
            ["both", "no_first", "fixed_second", "no_second", "two_each"]
            if tag == "double"
            else ["late", "neither"]
        ):
            net.drop_lower = mode in ("late", "neither", "no_first", "fixed_second")
            net.drop_upper = mode in ("neither", "no_second")
            a.locate35 = limited(first, 2) if mode == "two_each" else first
            b.locate35 = {
                "both": capture,
                "fixed_second": lambda *args: frozen[0],
                "two_each": limited(last, 2),
            }.get(mode, last)
            z, ids, _ = net(tokens, idx)
            preds[mode] = z.argmax(-1).cpu().numpy() == y
            lo = net.lower_ids.index_select(1, idx.npu()).cpu().numpy()
            hi = ids.cpu().numpy()
            selected[mode] = [pages(lo), pages(hi)]
    finally:
        a.locate35, b.locate35 = first, last
        net.drop_lower = tag == "late"
        net.drop_upper = False
    facts = {}

    def hit(ids):
        return ((ids[..., None] == p[:, :, None, :] // 4) & (ids[..., None] >= 0)).any(
            2
        )

    if tag == "double":
        lo, hi = selected["both"]
        other = selected["no_first"][1]
        facts["changed_set"] = (np.sort(hi, -1) != np.sort(other, -1)).any(-1)
        facts["changed_source"] = (hit(hi) != hit(other)).any(-1)
        facts["lo_all"] = hit(lo).all(-1)
        facts["hi_all"] = hit(hi).all(-1)
        facts["union_all"] = (hit(lo) | hit(hi)).all(-1)
        facts["extra_source"] = (hit(lo) & ~hit(hi)).any(-1)
        facts["union_2_2"] = (
            hit(selected["two_each"][0]) | hit(selected["two_each"][1])
        ).all(-1)
    else:
        facts["hi_all"] = hit(selected["late"][1]).all(-1)
    return preds, facts


def probe(net, tag, count):
    books = corpus("../nightbooks")
    digest = hashlib.sha256()
    for i in range(count):
        for task, c, views in (
            ("many", 5, 4),
            ("update", 2, 2),
            ("many", 4, 3),
            ("copy", 64, 1),
        ):
            s = 835102 + i * (1000 if task == "copy" else 100) + 10 + c
            outputs = []
            hits = []
            for flip in range(views):
                x, q, y, p = sample(
                    books,
                    np.random.default_rng(s),
                    8192,
                    1,
                    task,
                    "held",
                    flip,
                    count=c,
                    row=[i],
                    noise=i % 4,
                )
                for part in x, q, y, p:
                    digest.update(part.tobytes())
                pred, facts = measure(net, x, q, p, y, tag)
                outputs.append(pred)
                hits.append(facts)
            correct = {
                k: np.logical_and.reduce([r[k] for r in outputs])
                .reshape(-1, 64 if task == "copy" else 1)
                .all(1)
                for k in pred
            }
            log(
                book=i,
                task=task,
                size=c,
                n=len(next(iter(correct.values()))),
                right={k: int(v.sum()) for k, v in correct.items()},
                bits={k: np.packbits(v).tobytes().hex() for k, v in correct.items()},
                decisions=q.size * views,
                events={k: sum(int(r[k].sum()) for r in hits) for k in facts},
            )
    log(done=tag, books=count, digest=digest.hexdigest())


@torch.no_grad()
def run(card, run, tag, mode, label="final"):
    setup(int(card))
    root = Path("block48") / run
    net = load(root, tag, label)
    if mode == "test":
        eval35.root = root
        eval35.load = lambda *a, **kw: Adapter(net)
        eval35.run(card, "sparse", tag, "test")
    elif mode in ("probe", "smoke"):
        probe(net, tag, 16 if mode == "probe" else 1)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
