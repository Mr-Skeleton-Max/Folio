"""Queue the three local layers and KV projection while the host receives address codes."""

import torch, numpy as np
from torch.nn import functional as F
from ooc53 import History, Rotate, taps, align, scan, linear, norm, contiguous_read
from match53 import Match, pick
from improve import Host, Device
from matched53 import resident
from variants import fast_layout
import ooc53, head54
from contextlib import contextmanager


@contextmanager
def execute():
    old = (ooc53.block, ooc53.TokenLoss, head54.size)
    ooc53.block = block
    ooc53.TokenLoss = head54.Tiled
    head54.size = 512
    try:
        with fast_layout():
            yield
    finally:
        ooc53.block, ooc53.TokenLoss, head54.size = old


def experiment(net, x, c, mode):
    with execute():
        if mode == "xfull":
            return resident(net, x, c)
        if mode == "xram":
            return ooc53.train_stream(net, x, c, False, Host)
        if mode == "xdev":
            return ooc53.train_stream(net, x, c, False, Device)
        from sweep import sweep

        return sweep(net, x, c, mode)


def defer(tape, m, keys, history, ask, candidates):
    replay = tape.reverse
    ids, local, old = candidates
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
    token = (tape.block, tape.s)
    slots = None
    if replay and token in tape.slots:
        slots = (
            torch.from_numpy(tape.slots[token]).to(a.device, non_blocking=True).long()
        )
    prior = F.linear(a, m.query_gate, m.mix_bias)
    if getattr(tape, "stream_rank", False):
        from kernels.ascend.train.address import ActiveMatch, StreamRank

        dots = ActiveMatch.apply(table, local)
        chosen, conf, slots = StreamRank.apply(
            dots, prior, m.sim_gate, m.threshold, ids.float(), slots
        )
    else:
        loc, s1, s2, sim = Match.apply(table, local).unbind(2)
        sims = torch.stack((loc, 4 * s1, 4 * s2), -1)
        if getattr(tape, "fused_replay", False):
            from kernels.ascend.train.gate import Gate

            bias = Gate.apply(sims, m.sim_gate)
        else:
            bias = F.linear(sims, m.sim_gate)
        mix = (prior[:, :, None] + bias).softmax(-1)
        loc = (mix * sims).sum(-1)
        if slots is None:
            slots = pick(ids, 4 * loc.detach() + sim.detach())
        chosen = ids.gather(-1, slots.clamp_min(0)).masked_fill(slots < 0, -1)
        logits = (48 * loc + F.softplus(18 * (sim - m.threshold))).masked_fill(
            ids < 0, -1e4
        )
        ix = slots.clamp_min(0)
        conf = logits.log_softmax(-1).gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
    if token not in tape.routes:
        # Retrieve the discrete forward choices in one synchronization.
        host = torch.stack([chosen, slots], 0).cpu().numpy()
        tape.routes[token] = host[0]
        tape.slots[token] = host[1].astype(np.int8)
    return chosen, conf


def finish_block(tape, m, h, raw, keys, history, ask, embedding=None):
    s, n = tape.s, tape.n
    matrix = getattr(tape, "matrix_replay", False)
    if matrix:
        from kernels.ascend.train import stream_matrix

        encoded = stream_matrix.prepare(tape, m, keys, history, ask)
    elif not tape.reverse:
        with torch.no_grad():
            quant = (keys[..., -96:] * 256).round().clamp(-127, 127)
            lo = (quant * m.lo).sum(-1)
            hi = (quant * m.hi).sum(-1).remainder(320)
            address = (lo + 256 * hi).remainder(81920)

            def bits(z):
                return ((z[..., 48:62] >= 0).float() * m.bits[3, :14]).sum(-1)

            wr = torch.stack((address, bits(history), bits(ask)), -1).int()
            host = torch.empty(wr.shape, dtype=wr.dtype, pin_memory=True)
            host.copy_(wr, non_blocking=True)
            ticket = torch.npu.current_stream().record_event()
    direct = getattr(tape, "direct_codes", False)
    for i in range(2, 5):
        if direct and i == (2 if tape.reverse else 3):
            chosen, conf = stream_matrix.select(tape, m, encoded)
        layer = m.net.layers[i]
        layout = History(tape, i)
        h = stream_matrix.attention(layer, h, layout) if matrix else layer(h, layout)
    layer = m.net.layers[-1]
    if matrix == "direct":
        from kernels.ascend.train.queued import project

        a, k, v = project(layer, h, tape.common["cs"])
        k = k.flatten(2)
    elif getattr(tape, "fused_replay", False):
        from kernels.ascend.train.projections import READER, project

        a, k, v = project(layer, h, READER, None, tape.common["cs"])
        k = k.flatten(2)
    else:
        a, k, v = linear(norm(h, layer.attn), layer.qkv).view(1, n, 3, 4, 64).unbind(2)
        cs = tape.common["cs"]
        a = Rotate.apply(norm(a, layer.q), cs)
        k = Rotate.apply(norm(k, layer.k), cs).flatten(2)
    if embedding is None:
        embedding = m.net.embed(raw)
    val = tape.normalize(embedding[..., :64].float(), dim=-1).bfloat16()
    v = torch.cat((val, v.flatten(2)[..., 64:]), -1)
    kv = torch.cat((k, v), -1)[0]
    tape.put("read", kv)
    if matrix:
        if not direct:
            chosen, conf = stream_matrix.select(tape, m, encoded)
        if tape.n == tape.length:
            return stream_matrix.read(m, h, a, kv, chosen, conf, tape)
    elif tape.reverse:
        candidates = tape.candidates(None)
    else:
        ticket.synchronize()
        candidates = tape.candidates(host)
    if not matrix:
        chosen, conf = defer(tape, m, keys, history, ask, candidates)
    if tape.block == 1 and not torch.is_grad_enabled():
        # The terminal reader output has no downstream consumer during the
        # checkpoint pass. Its bank already contains every needed future KV.
        return None
    from host53 import pages

    if not hasattr(tape, "offsets"):
        tape.offsets = np.full(tape.length, -1, np.int32)
    if direct:
        cold, old = tape.packed_pages.result()
        del tape.packed_pages
    else:
        cold, old = pages(tape)
    if s:
        before = tape.get("read", old)
        kv = torch.cat((before[:64], kv, before[64:]))
    tape.remap = tape.upload(torch.from_numpy(cold))
    if matrix:
        return stream_matrix.read(m, h, a, kv, chosen, conf, tape)
    q = torch.arange(s, s + n, device=h.device)
    k, v = kv[None].chunk(2, -1)
    return contiguous_read(m, (h, a, k, v, q), chosen, conf, "joint", tape)


def block(tape, m, raw, bridge=None, skip=None):
    embedding = m.net.embed(raw)
    x = embedding.bfloat16()
    lex = taps(tape, m, x, "lex")
    keys = (
        m.local_keys(lex, normalize=tape.normalize)
        if tape.matrix_replay == "direct"
        else m.local_keys(lex)
    )
    phrase = lex if bridge is None else taps(tape, m, bridge, "bridge")
    hist = tape.normalize(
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
    if getattr(tape, "matrix_replay", False):
        from kernels.ascend.train.stream_matrix import attention

        h = attention(m.net.layers[1], z, History(tape, 1))
    else:
        h = m.net.layers[1](z, History(tape, 1))
    history, ask = align(tape, m, h, hist, mem)
    return finish_block(
        tape,
        m,
        h,
        raw,
        keys,
        history,
        ask,
        embedding if getattr(tape, "matrix_replay", False) else None,
    )
