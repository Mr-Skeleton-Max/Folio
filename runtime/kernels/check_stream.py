"""Replay held-out tokens through disk in single steps and compare to a resident run."""

import argparse
import os

import torch

from .evaluate import WEIGHTS, case
from .model import load
from .stream import Stream


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    model = load(args.weights, args.device)
    x, q, y = case(0, args.length)
    q, y = q[-64:], y[0, -64:]
    logits, chosen, _ = model(x, q)
    predictions = logits[0].argmax(-1).cpu()
    with Stream(model, args.folder, direct=args.direct) as stream:
        stream.prefill(x[0, : int(q[0])], args.tile)
        steps, anchors = [], []
        token = x[0, q[0]]
        for i in q:
            token = stream.step(token if args.generate else x[0, i]).argmax()
            steps.append(token)
            anchors.append(stream.upper_ids[0, 0, 0])
        got = torch.stack(steps).cpu()
        hits = (torch.stack(anchors) == chosen[0, :, 0]).sum().item()
        counts = sum(s["stream"].reads for s in stream.states)
        assert all(s["stream"].written == stream.t for s in stream.states)
        assert counts.min() > 0
        print(
            "greedy" if args.generate else "gold-prefix",
            "steps",
            stream.t,
            "resident correct",
            int((predictions == y).sum()),
            "disk correct",
            int((got == y).sum()),
            "agreement",
            int((got == predictions).sum()),
            "top anchor match",
            hits,
            "of",
            len(q),
            "index/KV pages read",
            counts,
        )
        if args.weights == WEIGHTS and not args.generate:
            assert int((got == predictions).sum()) >= 60 and int((got == y).sum()) >= 60


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cuda", "mps", "cpu"])
    p.add_argument("--folder", default=os.environ.get("FOLIO_SSD", "."))
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--direct", action="store_true")
    p.add_argument(
        "--generate", action="store_true", help="feed back the last prediction"
    )
    p.add_argument("--tile", type=int, default=512)
    p.add_argument(
        "--length", type=int, default=8192, choices=[512, 1024, 2048, 4096, 8192]
    )
    run(p.parse_args())
