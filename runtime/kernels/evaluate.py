"""Recreate the public 8k exact-copy panel. No precomputed addresses or target hints."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from block35.data35 import sample

from .model import load

WEIGHTS = "block52/exp1/identity-mixed-final.pt"


def case(i, size=8192):
    texts = np.memmap(
        Path(__file__).resolve().parents[2] / "nightbooks.bin", mode="r", dtype="<u2"
    ).reshape(-1, 8192)
    rng = np.random.default_rng(835102 + i * 1000 + 10 + 64)
    x, q, y, _ = sample(texts, rng, size, 1, "copy", "held", count=64, row=[i])
    return tuple(torch.from_numpy(a).long() for a in (x, q, y))


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    model = load(
        WEIGHTS,
        args.device,
        not args.reference,
        torch.float32 if args.fp32 else torch.bfloat16,
    )
    if args.training_path:
        model.train()
    correct = exact = steps = 0
    start = time.monotonic()
    for i in range(args.texts):
        x, q, y = case(i, args.length)
        logits, _, _ = model(x, q)
        ok = logits.argmax(-1).cpu() == y
        correct += int(ok.sum())
        exact += int(ok.reshape(-1, 64).all(-1).sum())
        steps += ok.numel()
        print(
            f"texts={i + 1} exact={exact}/{steps // 64} tokens={correct}/{steps} "
            f"elapsed={time.monotonic() - start:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--texts", type=int, default=1, choices=range(1, 65))
    parser.add_argument(
        "--length", type=int, default=8192, choices=[512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument(
        "--training-path",
        action="store_true",
        help="use training geometry with frozen weights",
    )
    run(parser.parse_args())
