"""Replay the original gated curriculum. Change only cue sampling and/or local key support."""
import sys
from pathlib import Path

import course
from replay import log

base_draw = course.draw
base_build = course.build


class CueSampler:
    def __init__(self, rng):
        self.rng = rng
        self.integers = rng.integers

    def choice(self, options, *args):
        if options == [8, 9, 11, 12, 13, 15, 16]:
            options = [8, 7, 6, 12, 13, 15, 16]
        return self.rng.choice(options, *args)


def draw(books, rng, t, held=False, wide=False):
    return base_draw(books, CueSampler(rng) if not held else rng, t, held, wide)


def shorter(kind,seed):
    model = base_build(kind,seed)
    mask = model.first.parametrizations.weight[0].mask
    assert mask.shape == (96,256)
    mask[:, :32].zero_()
    return model


if __name__=="__main__":
    card,tag=sys.argv[1:]
    assert tag in ("k8short","k7short","k7base")
    if tag.startswith("k7"):
        course.build = shorter
    if tag.endswith("short"):
        course.draw = draw
    course.root = Path("block38")
    # One sparse model per job. The same first/token threshold must hold twice.
    course.barrier = lambda folder,kind,step,digest,ready: ready
    log(run=tag,seed=3501,local_width=int(tag[1]),short_cues=tag.endswith("short"))
    course.run(card,"sparse",tag)
