"""Run both Table 2 mixed checkpoints on the original 64 texts, one at a time."""
from pathlib import Path
import sys
import json
import hashlib
import torch
from stack import setup
from residual51 import ResidualStack
from lm50 import Full
from eval48 import Adapter
import eval35

@torch.no_grad()
def evaluate(card, item):
    path = Path(item["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(path)
    sparse = item["model"] == "Folio-Mixed"
    net = ResidualStack("identity", 3501) if sparse else Full(12, 3501)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    net = net.eval().npu()
    tag, kind = ("identity", "sparse") if sparse else ("full12", "dense")
    model = Adapter(net.activate()) if sparse else net
    eval35.root = Path(".")
    eval35.load = lambda *a, **kw: model
    eval35.run(card, kind, tag, "test")
    records = (Path("out") / f"test-{tag}-{kind}.jsonl").read_text().splitlines()
    rows = [r for r in map(json.loads, records) if r["task"]=="copy"
            and r["size"]==64 and r["split"]=="held"]
    assert len(rows) == 64
    print(item["model"], "correct tokens", sum(r["right"] for r in rows), "/ 65536",
          "exact passages", sum(r["exact"] for r in rows), "/ 1024")

if __name__ == "__main__":
    card = int(sys.argv[1])
    setup(card)
    Path("out").mkdir(exist_ok=True)
    for item in json.loads(Path("../weights.json").read_text()):
        if item["model"].endswith("-Mixed"):
            evaluate(card, item)
            torch.npu.empty_cache()
