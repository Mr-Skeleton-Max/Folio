"""Fixed suffix, alternative chunk sizes, training trajectory and controlled mask interventions."""

from common63 import load, emit, Path, sha
from test61 import sparse, torch, F, metrics, root
import numpy as np, sys, csv, json, math, time
from contextlib import contextmanager
import variants, overlap


@contextmanager
def change(mode):
    old = variants.FastGeometry
    read = overlap.contiguous_read

    class Geometry(old):
        def __init__(self, tape, ledger):
            super().__init__(tape, ledger)
            if not ledger:
                return
            if mode in ("ledger8", "both8"):
                j = torch.arange(tape.s, tape.s + tape.n, device=self.flat.device)
                keys = torch.cat([torch.from_numpy(self.prev).to(j.device), j])
                key = keys.index_select(0, self.flat).reshape(-1, 1, 1, self.width)
                self.mask |= key < j.reshape(-1, 1, 512, 1) - 8192
            if mode in ("no_log", "both8"):
                tau = 64.0 * 8.0 ** (torch.arange(4) / 3.0)
                self.left = (
                    torch.exp2(
                        (511 - torch.arange(tape.n).remainder(512))[:, None] / tau
                    )
                    .bfloat16()
                    .npu()[None, :, :, None]
                )
                self.scale = None

    def gated(m, bank, chosen, conf, mode2, tape):
        if (
            mode == "off_both"
            or (mode == "off_low" and tape.block == 0)
            or (mode == "off_high" and tape.block == 1)
        ):
            tape.remap = torch.full_like(tape.remap, -1)
        if mode == "pages8":
            q = bank[-1]
            positions = m.positions(q, chosen, mode2)[:, :, 65:]
            tape.remap = tape.remap.masked_fill(positions < q[None, :, None] - 8192, -1)
        return read(m, bank, chosen, conf, mode2, tape)

    variants.FastGeometry = Geometry
    overlap.contiguous_read = gated
    try:
        yield
    finally:
        variants.FastGeometry, overlap.contiguous_read = old, read


def main(card):
    net = load(card)
    data = (root / "books.bin").read_bytes()
    meta = json.loads((root / "books.json").read_text())
    assert sha(data) == meta["sha"]
    ids = np.frombuffer(data, dtype="<u2")
    books = [r for r in meta["books"] if r["n"] >= 65536][:8]

    def test(k, stage, mode="normal", chunk=16384):
        losses = []
        with change(mode):
            for r in books:
                end = r["offset"] + r["n"]
                pair = ids[end - 1024 * k : end + 1].astype(np.int64)
                x = torch.from_numpy(pair[:-1].copy())
                y = torch.from_numpy(pair[-1024:]).npu()
                z = sparse(net, x, min(len(x), chunk))
                v, a = metrics(z, y)
                losses.append(v)
                logp = z.log_softmax(-1)
                entropy = float(-(logp.exp() * logp).sum(1).mean())
                emit(
                    stage=stage,
                    mode=mode,
                    chunk=chunk,
                    k=k,
                    book=r["book"],
                    loss=v,
                    hits=a,
                    entropy=entropy,
                    target=sha(pair[-1024:].data),
                )
        emit(
            stage_done=stage, mode=mode, chunk=chunk, k=k, ppl=math.exp(np.mean(losses))
        )

    for k, c in [(32, 8192), (32, 32768), (64, 8192)]:
        test(k, "final", chunk=c)
    stages = [
        r for r in csv.DictReader(open("block63/stages.csv")) if r["arm"] == "joint"
    ]
    for r in stages:
        path = Path("block62/exp2/joint") / r["file"]
        assert sha(path.read_bytes()) == r["sha256"]
        net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        for k in (8, 32, 64):
            test(k, path.stem)
    for mode in (
        "off_high",
        "off_low",
        "off_both",
        "pages8",
        "no_log",
        "ledger8",
        "both8",
    ):
        test(64, "final", mode)
    emit(done="diagnose")


if __name__ == "__main__":
    main(sys.argv[1])
