"""Defer the terminal block's selection until it is actually consumed."""

import torch
import numpy as np
import ooc53
import tape53
from compact53 import Frontier
from splitcost53 import DeviceFrontier
from host53 import compact
from torch.nn import functional as F
from match53 import Match, pick


class Cached:
    def __init__(self, *args):
        super().__init__(*args)
        self.blobs = {}

    def candidates(self, wr):
        name = self.block
        s = self.s
        if not self.reverse:
            if name not in self.addresses:
                self.addresses[name] = np.empty((self.length, 3), np.int32)
                self.queue[name] = np.zeros(81920 * 49 + 16384 * 17, np.int32)
            addr = self.addresses[name]
            addr[s : s + self.n] = wr.detach().int().cpu().numpy().reshape(self.n, 3)
            ids = np.empty((self.n, 64), np.int32)
            if tape53.ordinal()(
                addr.ctypes.data,
                self.queue[name].ctypes.data,
                ids.ctypes.data,
                s,
                self.n,
            ):
                raise ValueError("bad ordinal key")
            self.data[name, s] = ids
            if name == 1 and s + self.n < self.length:
                return None, None, None
        ids = self.data[name, s]
        if (name, s) in self.blobs:
            local, old = self.blobs.pop((name, s))
        else:
            local, old = compact(ids, self.offsets, s, self.n)
            if s + self.n < self.length:
                self.blobs[name, s] = local, old
        dev = self.tau.device
        return (
            torch.from_numpy(ids).to(dev, non_blocking=True).long()[None],
            torch.from_numpy(local).to(dev, non_blocking=True).float()[None],
            old,
        )


class Host(Cached, Frontier):
    pass


class Device(Cached, DeviceFrontier):
    pass


def extra(net, x, c, mode):
    store = {"delay": Host, "dev": Device}.get(mode)
    old = ooc53.route
    ooc53.route = defer
    try:
        if store is None:
            from advanced import test

            return test(net, x, c, mode)
        return ooc53.train_stream(net, x, c, False, store)
    finally:
        ooc53.route = old


def defer(tape, m, keys, history, ask):
    replay = tape.reverse and getattr(tape, "replay", False)
    if replay:
        ids, local, old = tape.candidates(None)
    else:
        with torch.no_grad():
            quant = (keys[..., -96:] * 256).round().clamp(-127, 127)
            lo = (quant * m.lo).sum(-1)
            hi = (quant * m.hi).sum(-1).remainder(320)
            address = (lo + 256 * hi).remainder(81920)

            def bits(z):
                return ((z[..., 48:62] >= 0).float() * m.bits[3, :14]).sum(-1)

            ids, local, old = tape.candidates(
                torch.stack((address, bits(history), bits(ask)), -1)
            )
    a = m.quant(ask)
    small = F.normalize(keys.unflatten(-1, (3, 96))[..., 1:, -24:], dim=-1) * 0.5
    codes = m.quant(torch.cat([keys[..., :96], small.flatten(-2)], -1))
    k = torch.cat((codes, m.quant(history)), -1)[0]
    tape.put("code", k)
    if ids is None:
        return None, None
    if len(old):
        k = torch.cat((k, tape.get("code", old)))
    table = torch.cat([k, torch.cat((codes, a), -1)[0]], 0)
    loc, s1, s2, sim = Match.apply(table, local).unbind(2)
    sims = torch.stack((loc, 4 * s1, 4 * s2), -1)
    prior = F.linear(a, m.query_gate, m.mix_bias)
    mix = (prior[:, :, None] + F.linear(sims, m.sim_gate)).softmax(-1)
    loc = (mix * sims).sum(-1)
    token = (tape.block, tape.s)
    if replay and token in tape.slots:
        slots = (
            torch.from_numpy(tape.slots[token]).to(a.device, non_blocking=True).long()
        )
    else:
        slots = pick(ids, 4 * loc.detach() + sim.detach())
    chosen = ids.gather(-1, slots.clamp_min(0)).masked_fill(slots < 0, -1)
    if token not in tape.routes:
        # Retrieve the discrete forward choices in one synchronization.
        host = torch.stack([chosen, slots], 0).cpu().numpy()
        tape.routes[token] = host[0]
        tape.slots[token] = host[1].astype(np.int8)
    logits = (48 * loc + F.softplus(18 * (sim - m.threshold))).masked_fill(
        ids < 0, -1e4
    )
    ix = slots.clamp_min(0)
    conf = logits.log_softmax(-1).gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
    return chosen, conf
