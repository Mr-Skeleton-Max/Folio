"""Measure a growing, file-backed PG19 stream using the published joint checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch

from .model import load
from .stream import Stream


def run(args):
    torch.set_num_threads(2)
    info = json.loads(Path("block61/books.json").read_text())
    (row,) = [r for r in info["books"] if r["n"] == 1048576]
    offset = row["offset"]
    x = np.fromfile(
        "block61/books.bin", dtype="<u2", count=row["n"] + 1, offset=2 * offset
    )
    assert hashlib.sha256(x).hexdigest() == row["sha"]
    ids = torch.from_numpy(x.astype(np.int64))
    model = load("block64/long/step64.pt", args.device)
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else torch.mps.synchronize
    with Stream(model, args.folder, direct=args.direct) as warm:
        warm.prefill(ids[:512])
        warm.step(ids[512]).argmax().item()
    del warm
    with Stream(model, args.folder, direct=args.direct) as stream:
        for k in (8, 16, 32, 64, 128, 256, 512, 1024):
            if k > args.k:
                break
            end = 1024 * k
            stop = end - 256
            start = stream.t
            sync()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            tick = clock()
            stream.prefill(ids[start:stop])
            sync()
            elapsed = clock() - tick

            def reads():
                return sum(s["stream"].reads for s in stream.states)

            old = reads()
            scores = []
            tick = clock()
            for token in ids[stop:end]:
                logits = stream.step(token)
                logits.argmax().item()
                scores.append(logits)
            sync()
            duration = clock() - tick
            mem = (
                torch.cuda.max_memory_allocated()
                if cuda
                else torch.mps.current_allocated_memory()
            )
            assert stream.t == end
            ce = torch.nn.functional.cross_entropy(
                torch.stack(scores), ids[stop + 1 : end + 1].to(args.device)
            )
            traffic = (reads() - old) * 4.0 / 256
            assert torch.isfinite(ce) and traffic.sum() <= 80
            print(
                json.dumps(
                    dict(
                        device=args.device,
                        direct=args.direct,
                        k=k,
                        prefill_tps=(stop - start) / elapsed,
                        decode_tps=256 / duration,
                        ce=ce.item(),
                        index_kib=traffic[0],
                        kv_kib=traffic[1],
                        **{("peak_mib" if cuda else "live_mib"): mem / 2**20},
                    )
                ),
                flush=True,
            )
            del scores, logits, ce


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cuda", "mps"])
    p.add_argument("--folder", default=os.environ.get("FOLIO_SSD", "."))
    p.add_argument("--direct", action="store_true")
    p.add_argument(
        "--k", type=int, default=8, choices=[8, 16, 32, 64, 128, 256, 512, 1024]
    )
    run(p.parse_args())
