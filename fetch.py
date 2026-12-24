"""Fetch only known files, check SHA-256 and place them where the experiments expect them."""
from pathlib import Path
from argparse import ArgumentParser
from hashlib import sha256
import json
import shutil
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runtime"
HUB = "1i23uy419234102/Folio"
REVISIONS = {"model":"56baf7aa960f0ef043a37960de3e8ff0dce0bd09",
             "dataset":"162979a7503cb2ac12a4557c36fa919c922aacc4"}

def install(kind, name, dst, digest, local):
    if not dst.resolve().is_relative_to(ROOT):
        raise ValueError(dst)
    if not dst.exists():
        repo_id = HUB if kind == "model" else HUB + "-Data"
        src = local / kind / name if local else Path(hf_hub_download(
            repo_id, name, repo_type=kind, revision=REVISIONS[kind]))
        if sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid download: {name}")
        dst.parent.mkdir(exist_ok=True, parents=True)
        with dst.open("xb") as target, src.open("rb") as original:
            shutil.copyfileobj(original, target)
    if sha256(dst.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Existing file differs: {dst}")
    print("Verified", dst.relative_to(ROOT))

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["mixed", "lm", "joint", "all", "data", "extension"])
    parser.add_argument("--local", type=Path, help="Offline root with model/ and dataset/ subfolders")
    args = parser.parse_args()
    for item in json.loads((ROOT / "weights.json").read_text()):
        model = item["model"]
        if (args.panel == "extension" and model == "Folio-Joint-8k") or args.panel == "all" or (args.panel == "mixed" and model.endswith("-Mixed")) or (
            args.panel == "lm" and model.endswith("-LM")) or (
            args.panel == "joint" and model in ("Folio-Joint", "Full-LM")):
            install("model", model + ".pt", RUN / item["path"], item["sha256"], args.local)
    for line in (ROOT / "data.sha256").read_text().splitlines():
        digest, name = line.split()
        if name.endswith(".csv") or name == "block60/manifest.json":
            continue
        if args.panel == "mixed" and name != "nightbooks.bin":
            continue
        if args.panel == "lm" and not name.startswith("block60/data/"):
            continue
        if args.panel == "joint" and not (name.startswith("block61/") or name in
                ("block60/data/test.bin", "block60/data/manifest.json", "nightbooks.bin")):
            continue
        dest = RUN if name.startswith("block") else ROOT
        install("dataset", name, dest / name, digest, args.local)

if __name__ == "__main__":
    main()
