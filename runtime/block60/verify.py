"""Preflight the exact bytes both arms will consume. No training code or model import."""

import hashlib, json, sys
from pathlib import Path
import numpy as np


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


d = Path(sys.argv[1])
m = json.loads((d / "manifest.json").read_text())
training = hashlib.sha256()
used = set()
known = set()
for split, n in [("dev", 32), ("test", 64), ("train", 40960)]:
    lines = (d / (split + ".jsonl")).read_bytes()
    assert sha(lines) == m[split]["map_sha"]
    rows = [json.loads(line) for line in lines.splitlines()]
    books = {r[2] for r in rows}
    assert len(rows) == n and len(books) == m[split]["books"] and not (books & known)
    known.update(books)
    if split == "train" and len(sys.argv) > 2:
        earlier = json.loads(Path(sys.argv[2]).read_text())
        assert earlier["tok"] == m["tokenizer"]
        overlap = books & {x.rstrip("/").split("/")[-1] for x in earlier["books"]}
        print("overlap with prior training books", len(overlap))
        assert not overlap
    for offset in range(0, n, 2048):
        name = f"train{offset // 2048:02}.bin" if split == "train" else split + ".bin"
        part = (d / name).read_bytes()
        assert sha(part) == m["files"][name]
        a = np.frombuffer(part, dtype="<u2").reshape(-1, 8192)
        assert len(a) == min(2048, n - offset) and a.max() < 32000
        for x, r in zip(a, rows[offset : offset + len(a)], strict=True):
            h = sha(x.data)
            assert h == r[-1] and h not in used
            used.add(h)
        if split == "train":
            training.update(part)
    print("verified", split, len(books), n)
print("digest", training.hexdigest(), flush=True)
(d / "verified.sha256").write_text(training.hexdigest() + "\n")
