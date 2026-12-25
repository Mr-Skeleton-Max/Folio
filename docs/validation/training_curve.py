"""Rebuild the README training comparison from the measured update times."""
import csv
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def records(name):
    with (HERE / f"train-910b3-{name}.jsonl").open() as f:
        return [json.loads(line) for line in f]


def measurements():
    resident = records("reader")
    rates = []
    for arm in ("folio", "full"):
        runs = [r for r in resident if r["run"].startswith(f"f6-{arm}-")]
        assert len(runs) == 2 and all(len(r["times"]) == 384 for r in runs)
        rates.append(8192 / mean(r["ms"] for r in runs) * 1000)
    yield "8k", *rates

    folio = records("curve")
    deep = [r for r in records("deep") if r.get("experiment") == "replay"
            and r["arm"] == "full" and r["mode"] == "deep" and r["card"] == 0]
    with (HERE.parents[1] / "paper/data/74_steps.csv").open() as f:
        paper = list(csv.DictReader(f))
    for k in (32, 64, 128, 256, 512, 768, 1024):
        n = 1024 * k
        # One warmup and the same three training examples on both paths.
        times = []
        for rows in (folio, deep if k <= 128 else paper):
            steps = [r for r in rows if int(r["n"]) == n and int(r["step"]) <= 3]
            assert [int(r["step"]) for r in steps] == [0, 1, 2, 3]
            identity = [(int(r["card"]), r["digest"]) for r in steps]
            if times:
                assert identity == reference, f"input or device mismatch at {n}"
            else:
                reference = identity
            times.append(n / mean(float(r["secs"]) for r in steps[1:]))
        yield "1M" if k == 1024 else f"{k}k", *times


def plot(rows):
    import matplotlib.pyplot as plt

    labels, folio, full = zip(*rows)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.subplots_adjust(left=.075, right=.895, top=.79, bottom=.13)
    fig.text(.075, .905, "Training throughput by context length", weight="bold",
             color="#152535", size=16)
    fig.text(.075, .835, "Input tokens/s   ·   One Ascend 910B3   ·   Full AdamW updates",
             color="#415467", size=10)
    ax.set(ylim=(0, 205), xlim=(-.12, len(labels)-.80))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(0, 201, 50), ["0", "50k", "100k", "150k", "200k"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors="#415467")
    ax.grid(axis="y", color="#dce4ea")
    for values, name, color, style in [
        (folio, "Folio", "#007663", "o-"),
        (full, "Full attention", "#ac430c", "s--"),
    ]:
        ax.plot([y/1000 for y in values], style, label=name, color=color, lw=2.5, ms=6)
        ax.annotate(f"{values[-1]:,.0f}", (len(labels)-1, values[-1]/1000),
                    xytext=(12, 0), textcoords="offset points", va="center",
                    fontsize=11, color=color, weight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.11,1.31), frameon=False)
    fig.savefig(HERE / "train-910b3-curve.png", dpi=180, facecolor="white")


if __name__ == "__main__":
    import sys
    data = list(measurements())
    for label, a, b in data:
        print(f"| {label} | {a:,.0f} | {b:,.0f} | {a/b:.2f}× |")
    if "--plot" in sys.argv:
        plot(data)
