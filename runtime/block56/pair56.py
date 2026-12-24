"""Compare the first pre-clipping million-token gradient, outside the timed sample."""

from pathlib import Path
import os
import torch
import numpy as np
from streamtrain import grad
from replay import log
from torch.nn.functional import cosine_similarity


def pair(fn):
    path = Path(os.environ["LEDGER_PAIR"])
    save = os.environ["LEDGER_ROLE"] == "source"
    first = True

    def inner(net, x, *args, **kwargs):
        nonlocal first
        loss, t = fn(net, x, *args, **kwargs)
        if not first:
            return loss, t
        first = False
        g = grad(net).float().cpu()
        routes = np.stack([t.routes[k] for k in sorted(t.routes)])
        if save:
            with path.open("xb") as f:
                np.savez(f, x=x.numpy(), g=g.numpy(), routes=routes, loss=loss)
            log(reference=loss, routes=routes.size, parameters=g.numel())
        else:
            with np.load(path, allow_pickle=False) as z:
                assert np.array_equal(z["x"], x.numpy())
                ref = torch.from_numpy(z["g"]).double()
                delta = float((g.double() - ref).norm() / ref.norm())
                cos = float(cosine_similarity(g.double(), ref, dim=0))
                changed = int(np.count_nonzero(routes != z["routes"]))
                drift = abs(loss - float(z["loss"]))
                log(
                    million=True,
                    loss_difference=drift,
                    cos=cos,
                    rel=delta,
                    changes=changed,
                    routes=routes.size,
                )
        return loss, t

    return inner
