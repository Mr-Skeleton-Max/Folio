"""Check CPU-tape gradients against native autograd with exactly the same tile boundaries."""

import sys
import torch
import numpy as np
from torch.nn import functional as F
from tape53 import Tape
from ooc53 import segment, train_stream
from streamtrain import raw_input, ready, grad
from task import corpus
from stack import setup
from replay import log


class ResidentTape(Tape):
    def __init__(self, raw, c, stop):
        super().__init__(raw, c)
        self.stop = stop
        self.tau = (64.0 * 8.0 ** (torch.arange(4) / 3.0)).npu()

    def put(self, key, x, tail=False):
        self.states.setdefault((self.block, key), []).append(x.reshape(x.shape[0], -1))

    def get(self, key, indices=None):
        rows = self.states[self.block, key][: self.s // self.n]
        if indices is None:
            y = rows[-1]
        else:
            y = torch.cat(rows, 0).index_select(0, torch.from_numpy(indices).npu())
        return y.detach() if self.stop else y


def test(tr, t, c, tail):
    x = raw_input(tr, t, False, 0)
    if tail:
        x[-c:] = x[:c].clone()
    ref = None
    for mode in ("resident", "ram", "stop"):
        net = ready()
        if mode == "ram":
            cost, tape = train_stream(net, x, c, tail)
        else:
            tape = ResidentTape(x, c, mode == "stop")
            cost = 0.0
            for s in range(0, t, c):
                loss, scale = segment(tape, net, s, False, tail)
                cost = cost + loss * scale
            cost.backward()
            cost = float(cost)
        g = grad(net).double()
        if ref is None:
            ref = g
            routes = tape.routes
        match = sum(np.count_nonzero(routes[k] != v) for k, v in tape.routes.items())
        log(
            mode=mode,
            n=t,
            c=c,
            tail=tail,
            loss=cost,
            route_changes=match,
            cos=float(F.cosine_similarity(ref, g, dim=0)),
            rel=float((ref - g).norm() / ref.norm()),
            dist=float((ref - g).norm()),
            cross=tape.cross,
        )
        del net, g, tape


if __name__ == "__main__":
    setup(int(sys.argv[1]))
    tr = corpus("../train")
    for t, c in [(4096, 1024), (8192, 4096)]:
        for tail in [False, True]:
            test(tr, t, c, tail)
