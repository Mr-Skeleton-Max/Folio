"""Render vector panels directly from archived CSV and JSON files."""

import csv, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
src = here.parent / "data"


def rows(s):
    with (src / (s + ".csv")).open() as f:
        return list(csv.DictReader(f))


def one(s, **kw):
    r = [v for v in rows(s) if all(v[k] == str(x) for k, x in kw.items())]
    assert len(r) == 1, (s, kw)
    return r[0]


plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8e969c",
        "axes.linewidth": 0.6,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "lines.linewidth": 1.45,
        "lines.markersize": 4,
    }
)
orange, blue, grey, green = "#cc520e", "#1467aa", "#5c6470", "#008072"


def layout(names):
    fig, axs = plt.subplots(1, 3, figsize=(7.04, 2.23))
    fig.subplots_adjust(left=0.065, right=0.984, bottom=0.24, top=0.858, wspace=0.36)
    for i, (ax, n) in enumerate(zip(axs, names)):
        ax.set_title(
            f"({chr(97 + i)}) {n}", weight="bold", loc="left", fontsize=8.2, pad=6
        )
        ax.grid(axis="y", color="#dae0e4", lw=0.5)
        ax.set_axisbelow(True)
    return fig, axs


def line(ax, v, c, label, m="o", ls="-"):
    ax.plot(range(len(v)), v, marker=m, c=c, label=label, ls=ls)


def finish(fig, name):
    fig.savefig(here / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def lengths(ax, n):
    ax.set_xticks(
        range(n),
        ["8k", "16k", "32k", "64k", "128k", "256k", "512k", "1M"][-n:],
        rotation=35,
        ha="right",
    )


fig, (a, b, c) = layout(["Paired success", "Page coverage", "Exact copying"])
w = [6, 7, 8, 10]
for tag, color, lab, m in [
    ("k8base", blue, "8-token key", "s"),
    ("k7base", orange, "7-token key", "o"),
]:
    for style, model in [("-", tag), ("--", tag[:-4]+"short")]:
        a.plot(w, [int(one("38_combined",model=model,width=k)["exact"])/2.56 for k in w],
               label=lab if style=="-" else "_",color=color,marker=m,ls=style,
               markerfacecolor="white" if style=="--" else color,linewidth=1.25,markersize=3.5)
a.set_xticks(w)
a.set_xlabel("Prompt tokens", labelpad=2)
a.set_ylim(0, 108)
a.legend(loc="lower right")
for arm, col, label, m in [
    ("u2", grey, "2 tokens", "^"),
    ("u8", blue, "8 tokens", "s"),
    ("u4", orange, "4 tokens", "o"),
]:
    v = [z for z in rows("42_stream_summary") if z["model"] == arm and z["length"] != "all"]
    assert len(v) == 8, (arm, len(v))
    for ax, k, div in [(b, "HITS", 448), (c, "exact", 24)]:
        line(
            ax,
            [
                100 * (448 - int(z["missing"]) if k == "HITS" else int(z[k])) / div
                for z in v
            ],
            col,
            label,
            m,
        )
for ax in b, c:
    lengths(ax, 8)
for ax in a, b, c:
    ax.set_ylim(0, 107)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
for ax in (b,c):
    ax.set_xlabel("Prefix length",labelpad=0)
b.legend(loc="lower left",handlelength=1.2)
c.legend(loc="lower left",handlelength=1.2,fontsize=7,labelspacing=0.15,frameon=True,edgecolor="none",facecolor="white",framealpha=.95)
finish(fig, "address")
fig, (a, b, c) = layout(
    ["Pretraining PPL", "Joint training PPL", "Exact copy at 1M"]
)
for k, col, lab, m in [
    ("f", blue, "Full (12 layers)", "s"),
    ("u", orange, "Folio", "o"),
]:
    line(
        a,
        [float(r[k]) for r in rows("61_panels") if r["cohort"] == "128k"],
        col,
        lab,
        m,
    )
a.set_xticks(range(5), ["8k", "16k", "32k", "64k", "128k"])
a.set_ylim(30, 33)
a.legend(loc="upper left")
a.set_xlabel("Prefix length", labelpad=2)
for k, col, mark in [(64, orange, "o"), (32, green, "s"), (8, blue, "^")]:
    v = [
        z
        for z in rows("63_diagnostics")
        if z["stage"].startswith(("mixed-4096", "mixed-8192")) and int(z["k"]) == k
    ]
    b.plot(
        [3750, 4750, 6250, 7750, 8750],
        [float(z["ppl"]) for z in v],
        color=col,
        marker=mark,
        label=f"{k}k",
    )
b.set_xticks([3750, 6250, 8750], ["3,750", "6,250", "8,750"])
b.set_xlabel("Joint updates", labelpad=2)
b.set_ylim(0, 174)
b.legend(loc="upper left", handlelength=1.3)
for i, (arm, col, lab) in enumerate(
    [("reset", blue, "8k resets"), ("long", orange, "64k history")]
):
    vals = [
        int(one("64_retrieval", arm=arm, k=1024, kind="copy")["exact"]),
        int(one("64_growth", arm=arm, k=1024)["exact"]),
    ]
    bars = c.bar(
        np.arange(2) + (i - 0.5) * 0.36,
        [100 * vals[0] / 64, 100 * vals[1] / 24],
        0.35,
        label=lab,
        color=col,
    )
    c.bar_label(bars, labels=[f"{vals[0]}/64", f"{vals[1]}/24"], padding=2, fontsize=7)
c.set_xticks([0, 1], ["Fixed", "Stream"])
c.set_ylim(0, 122)
c.set_yticks([0, 50, 100], ["0", "50", "100%"])
c.legend(loc="upper left", handlelength=0.9, borderpad=0.1)
finish(fig, "horizon")
fig, (a,b,c)=layout(["Decode (tokens/s)", "Device peak (GiB)", "Train (k tokens/s)"])
fig.subplots_adjust(left=.057,right=.987,wspace=.32)
for arm,color,label,marker in (("full",blue,"Full","s"),("ssd",orange,"Folio","o")):
    series = json.loads((src/"70_intervals.json").read_text())[arm][1:]
    line(a,[float(r["rate"]) for r in series],color,label,marker)
    line(b,np.maximum.accumulate([float(r["peak"])/1024 for r in series]),color,label,marker)
a.set_ylim(bottom=0)
b.set_yscale("log",base=2)
b.set_yticks([.25,.5,1,2,4,8,16],["0.25","0.5","1","2","4","8","16"])
for ax in (a,b):
    lengths(ax,8)
    ax.legend(loc="best",handlelength=1.15,fontsize=7)
v=rows("74_paired")
assert [int(row["tokens"])//1024 for row in v]==[32,64,128,256,512,768,1024]
for arm, color, label, marker in (("full",blue,"Full","s"),("folio",orange,"Folio","o")):
    line(c,[float(z[arm])/1e3 for z in v],color,label,marker)
c.set_ylim(0,72)
c.set_yticks([0,20,40,60])
c.set_xticks(range(7),["32k","64k","128k","256k","512k","768k","1M"],rotation=35,ha="right")
c.legend(loc="upper right",handlelength=1.15,fontsize=7, ncol=2, columnspacing=.9)
for ax in a,b,c:
    ax.set_xlabel("Sequence length",labelpad=0)
finish(fig,"systems")

# The access bound and two paired interventions on the same book endings.
fig,(a,b,c)=layout(["SSD reads (KiB/step)","Mask one reader","Limit read distance"])
fig.subplots_adjust(left=.056,right=.987,wspace=.38)
flow=json.loads((src/"70_intervals.json").read_text())["ssd"][1:]
line(a,[sum(r["decode_io"][:2])*4/r["n"] for r in flow],orange,"Measured")
a.axhline(80,color=blue,ls="--",lw=1.25,label="Bound")
a.set_ylim(0,89)
a.set_yticks([0,20,40,60,80])
lengths(a,8)
a.legend(loc="lower right",handlelength=1.2)
a.set_xlabel("Sequence length",labelpad=0)
for ax,name,modes,labels in [(b,"65_ablation",["off_low","off_high"],["First","Second"]),
                            (c,"65_age",["keep8192","keep131072"],["8k","128k"])]:
    for j,(mode,label,col) in enumerate(zip(modes,labels,[orange,blue])):
        r=[x for x in rows(name) if x["mode"]==mode]
        assert [int(x["shift"]) for x in r]==[-72,-48,-24,0,24,48,72]
        delta=[float(x["after"])-float(x["before"]) for x in r]
        ax.bar(np.arange(7)+.185*(2*j-1),delta,width=.35,color=col,label=label)
    ax.set_ylim(0,1.6)
    ax.set_yticks([0,.4,.8,1.2])
    ax.set_xticks(range(7),["1","2","3","4","5","6","7"])
    ax.set_xlabel("Book ending",labelpad=1)
    ax.set_ylabel("Loss increase (nats)",labelpad=1,fontsize=7)
    ax.legend(loc="upper center",ncol=2,fontsize=7,columnspacing=1,handlelength=1)
finish(fig,"remote")
