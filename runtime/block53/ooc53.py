"""Whole-sequence, two-block language training through a CPU tape.

At no point do we concatenate full-sequence hidden states on the NPU. Adjoints
from every later tile are accumulated in the producer's original host rows.
"""

import torch
import torch.nn.functional as F
import numpy as np
from stack import norm, linear
from fast35 import window
from geometry53 import History, scan, begin, Rotate
from tape53 import Tape
from fusion35 import Filter
from match53 import Match, pick
from fast53 import contiguous_read, TokenLoss


def taps(tape, model, x, key):
    r = linear(norm(x, model.unit), model.reduce)
    tape.put(key, r[0, -7:], tail=True)
    r = torch.cat([tape.get(key)[None], r], 1) if tape.s else F.pad(r, (0, 0, 7, 0))
    if getattr(tape, "matrix_replay", False):
        from kernels.ascend.train.native import window as tiled_window

        return tiled_window(r.contiguous(), 8).flatten(2)
    return window(r, 8).flatten(2)


def align(tape, m, h, hist, mem):
    if getattr(tape, "matrix_replay", False) == "direct":
        from kernels.ascend.train.queued import Align

        proj, raw_gate = Align.apply(h, m.unit, m.second.weight, m.gate.weight)
    else:
        x = norm(h, m.unit)
        proj = linear(x, m.second).float()
        raw_gate = linear(x, m.gate).float()
    normalize = getattr(tape, "normalize", F.normalize)
    query = mem + 0.12 * normalize(proj, dim=-1)
    stats = torch.stack(
        [(hist * mem).sum(-1), mem.square().sum(-1), hist.square().sum(-1)], -1
    )
    gates = raw_gate + m.affinity(stats)
    values = (torch.stack((hist, query), 2) * gates.exp()[..., None]).flatten(2)
    taps = m.sign[:, None, :] * m.lag.exp()[..., None]
    tape.put("align", values[0, -23:], tail=True)
    if tape.s:
        prefix = F.pad(tape.get("align")[None], (0, 0, 41, 0))
        values = torch.cat((prefix, values), 1)
    pooled = Filter.apply(values, taps.flatten(1))[:, -tape.n :]
    return normalize(pooled.reshape(1, tape.n, 2, 96), dim=-1, eps=1e-5).unbind(2)


def route(tape, m, keys, history, ask):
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
    if len(old):
        k = torch.cat((k, tape.get("code", old)))
    table = torch.cat([k, torch.cat((codes, a), -1)[0]], 0)
    loc, s1, s2, sim = Match.apply(table, local).unbind(2)
    sims = torch.stack((loc, 4 * s1, 4 * s2), -1)
    prior = F.linear(a, m.query_gate, m.mix_bias)
    mix = (prior[:, :, None] + F.linear(sims, m.sim_gate)).softmax(-1)
    loc = (mix * sims).sum(-1)
    token = (tape.block, tape.s)
    if replay:
        slots = (
            torch.from_numpy(tape.slots[token]).long().to(a.device, non_blocking=True)
        )
    else:
        slots = pick(ids, 4 * loc.detach() + sim.detach())
        if tape.reverse:
            # Straight-through derivatives must refer to the actual forward graph.
            tape.rerank += int(
                np.count_nonzero(slots.cpu().numpy() != tape.slots[token])
            )
            slots = torch.from_numpy(tape.slots[token]).long().npu()
        else:
            tape.slots[token] = slots.cpu().numpy().astype(np.int8)
    logits = (48 * loc + F.softplus(18 * (sim - m.threshold))).masked_fill(
        ids < 0, -1e4
    )
    ix = slots.clamp_min(0)
    chosen = ids.gather(-1, ix).masked_fill(slots < 0, -1)
    conf = logits.log_softmax(-1).gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
    if replay:
        return chosen, conf
    sel = chosen.detach().cpu().numpy()
    if tape.reverse:
        if not np.array_equal(tape.routes[token], sel):
            raise RuntimeError("checkpoint recomputation changed page selection")
    else:
        tape.routes[token] = sel
    return chosen, conf


def reader(tape, m, h, raw, chosen, conf):
    s, n = tape.s, tape.n
    for i in range(2, 5):
        h = m.net.layers[i](h, History(tape, i))
    layer = m.net.layers[-1]
    a, k, v = linear(norm(h, layer.attn), layer.qkv).view(1, n, 3, 4, 64).unbind(2)
    cs = tape.common["cs"]
    a = Rotate.apply(norm(a, layer.q), cs)
    k = Rotate.apply(norm(k, layer.k), cs).flatten(2)
    val = F.normalize(m.net.embed(raw)[..., :64].float(), dim=-1).bfloat16()
    v = torch.cat((val, v.flatten(2)[..., 64:]), -1)
    kv = torch.cat((k, v), -1)[0]
    tape.put("read", kv)
    if tape.block == 1 and not torch.is_grad_enabled():
        # The terminal reader output has no downstream consumer during the
        # checkpoint pass. Its bank already contains every needed future KV.
        return None
    q = torch.arange(s, s + n, device=h.device)
    from host53 import pages

    if not hasattr(tape, "offsets"):
        tape.offsets = np.full(tape.length, -1, np.int32)
    cold, old = pages(tape)
    if s:
        before = tape.get("read", old)
        kv = torch.cat((before[:64], kv, before[64:]))
    tape.remap = torch.from_numpy(cold).to(h.device, non_blocking=True)
    k, v = kv[None].chunk(2, -1)
    return contiguous_read(m, (h, a, k, v, q), chosen, conf, "joint", tape)


def block(tape, m, raw, bridge=None, skip=None):
    x = m.net.embed(raw).bfloat16()
    lex = taps(tape, m, x, "lex")
    keys = m.local_keys(lex)
    phrase = lex if bridge is None else taps(tape, m, bridge, "bridge")
    hist = F.normalize(
        linear(F.pad(phrase[:, :, :224], (0, 32)), m.write).float(), dim=-1
    )
    first = m.net.layers[0]
    mem = scan(tape, first, hist)
    z = (
        (x if bridge is None else bridge * 0.01)
        + linear(phrase, m.mix) * 0.04
        + linear(mem.bfloat16(), first.read) * 0.25
    )
    if skip is not None:
        z = z + skip
    h = m.net.layers[1](z, History(tape, 1))
    history, ask = align(tape, m, h, hist, mem)
    chosen, conf = route(tape, m, keys, history, ask)
    return reader(tape, m, h, raw, chosen, conf)


def segment(tape, net, s, reverse, last_only):
    tape.matrix_replay = getattr(net, "matrix_replay", False)
    tape.stream_rank = getattr(net, "replay_bank_bytes", None) is not None
    tape.fused_replay = getattr(net, "fused_replay", False)
    if tape.matrix_replay == "direct":
        # Fused unit_norm keeps the epsilon branch of the derivative on
        # device, including on the return path through historical rows.
        from kernels.ascend.train.native import normalize

        tape.normalize = normalize
    else:
        tape.normalize = F.normalize
    begin(tape, s, reverse)
    if tape.matrix_replay == "direct":
        # Include the next tile's first label in the same asynchronous copy.
        tokens = tape.upload(tape.raw[s : s + tape.n + 1])
        raw = tokens[: tape.n][None]
    else:
        raw = tape.raw[s : s + tape.n].to(tape.tau.device, non_blocking=True)[None]
    tape.block = 0
    bridge, skip = block(tape, net.lower, raw)
    tape.block = 1
    h = block(tape, net.upper, raw, bridge, skip)
    if not torch.is_grad_enabled():
        return None, 0
    target = (
        tokens[1:]
        if tape.matrix_replay == "direct"
        else tape.raw[s + 1 : s + tape.n + 1].to(tape.tau.device, non_blocking=True)
    )
    weight = net.upper.net.embed.weight
    w = torch.cat(
        [0.16 * tape.normalize(weight[:, :64].float(), dim=-1), weight[:, 64:]], -1
    ).bfloat16()
    if last_only and s + tape.n < tape.length:
        return h[0, 0, 0].float() * 0, 0
    if tape.fused_replay:
        from kernels.ascend.train.ce import Fused

        loss = Fused.apply(h[0, : len(target)], w, target, 2048)
    else:
        loss = TokenLoss.apply(h[0, : len(target)], w, target, 512)
    return loss, len(target) / (tape.n - 1 if last_only else tape.length - 1)


def train_stream(net, raw, chunk, last_only=False, storage=Tape):
    assert (
        net.tag == "identity"
        and not net.explore
        and not net.drop_lower
        and not net.drop_upper
    )
    tape = storage(raw, chunk)
    tape.tau = (64.0 * 8.0 ** (torch.arange(4) / 3.0)).npu()
    # All preceding tiles checkpoint only cross-tile states, not internal activations.
    with torch.no_grad():
        for s in range(0, tape.length - chunk, chunk):
            segment(tape, net, s, False, last_only)
            torch.npu.current_stream().synchronize()
    total = 0.0
    for s in range(tape.length - chunk, -1, -chunk):
        last = s + chunk == tape.length
        loss, scale = segment(tape, net, s, not last, last_only)
        tape.back(loss, scale)
        total += float(loss) * scale
        del loss
    return total, tape
