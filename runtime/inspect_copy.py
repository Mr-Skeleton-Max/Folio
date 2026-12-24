"""CPU check of the 1,024 held-out 64-token copy questions in Table 2."""
from pathlib import Path
import numpy as np
from block35.data35 import sample

texts = np.memmap(Path(__file__).resolve().parents[1] / "nightbooks.bin",
                  mode="r", dtype="<u2").reshape(-1, 8192)
total = 0
for i in range(64):
    rng = np.random.default_rng(835102 + i * 1000 + 10 + 64)
    x, q, y, sources = sample(texts, rng, 8192, 1, "copy", "held", count=64, row=[i])
    assert np.array_equal(x[:, q + 1], y)
    assert np.array_equal(np.take_along_axis(x, sources[..., 0], 1), y)
    assert np.all(sources[..., 0] < q)
    total += y.size
assert total == 65536
print(f"Verified {total // 64} passages, {total} next-token labels across 64 texts.")
