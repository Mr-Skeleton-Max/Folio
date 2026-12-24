"""Measure the SSD engine used for the published prefill and decode intervals."""
import argparse

import measure69
import prefill66
import scan69
import serve


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("card", type=int, nargs="?", default=0)
    parser.add_argument("max_k", type=int, nargs="?", default=1024,
                        choices=[8, 16, 32, 64, 128, 256, 512, 1024])
    args = parser.parse_args()
    prefill66.Stream66.prefill = measure69.measured
    serve.disk_engine = scan69.disk_engine
    serve.run(args.card, "folio", "speed", args.max_k)
