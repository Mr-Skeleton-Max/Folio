"""Four 8k query groups over a common 32k tile and its compact history."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from .address import ActiveMatch, StreamRank, coeff
from .groups import submit
from .native import launch
from .reader import N, _geometry
from .stream_ops import Gather

T = 8192
ROWS = 4 * T
SPAN = 81920
# train_group: (forward, backward) for each of four consecutive query groups.
FIRST_READER = 14


@lru_cache(4)
def geometry(decay, version):
    first, _ = _geometry(decay, version)
    later = torch.cat((first[:5], first[4:5]))
    # 2^(-distance/tau) vanishes in FP32 for all four heads beyond this span.
    tau = torch.tensor([64.0, 128.0, 256.0, 512.0], device=decay.device)
    d = torch.arange(SPAN - 1, -1, -1, device=decay.device, dtype=torch.float32)
    return first, later, torch.exp2(-d[:, None] / tau).reshape(-1)


class Matrix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, kv, chosen, conf, bias, offset, layer, tape):
        if (
            a.shape != (1, ROWS, 4, 64)
            or kv.ndim != 2
            or kv.shape[1] != 512
            or kv.shape[0] < ROWS
            or a.dtype != torch.bfloat16
            or kv.dtype != a.dtype
            or chosen.shape != (1, ROWS, 4)
            or conf.shape != chosen.shape
            or conf.dtype != torch.float32
        ):
            raise ValueError("expected U4 queries over a packed 32k history tile")
        first, later, reverse = geometry(layer.decay, layer.decay._version)
        # pack_pages places the 64 preceding rows first. Each historical
        # page is inserted once in order, and a partial page is always local.
        if not tape.s:
            kv = F.pad(kv, (0, 0, 64, 0))
        k, v = kv.view(-1, 2, 256).transpose(0, 1).contiguous().unbind()
        q = torch.arange(tape.s, tape.s + ROWS, device=a.device, dtype=torch.int32)
        start = (chosen.int() + 1) & -4
        distance = q[None, :, None] - start
        if tape.length == ROWS:
            pos = torch.where((chosen >= 0) & (distance > 64), start + 64, -1)
        else:
            pos = tape.remap if tape.remap.size(-1) == 4 else tape.remap[:, :, ::4]
            if not tape.s:
                pos = torch.where(pos < 0, pos, pos + 64)
        meta = torch.cat((chosen.float(), conf, pos.float(), distance.float()), -1)
        par = torch.cat((bias, layer.scale_conf, offset, bias, reverse))
        saved = meta.new_empty((4, 8 * N + N // 4))
        work = meta.new_empty(7 * N)
        head = meta.new_empty((1, ROWS, 64))
        out = torch.empty_like(a)
        for i in range(4):
            t = slice(i * T, (i + 1) * T)
            submit(
                FIRST_READER + i * 2,
                a[:, t],
                k,
                v,
                meta[:, t],
                par,
                later if tape.s or i else first,
                saved[i],
                work,
                out[:, t],
                head[:, t],
            )
        ctx.pad = 0 if tape.s else 64
        ctx.save_for_backward(a, k, v, meta, par, first, saved, head)
        return out, head

    @staticmethod
    def backward(ctx, dy, dh):
        a, k, v, meta, par, first, saved, head = ctx.saved_tensors
        work = meta.new_empty(10 * N + 4 * T)
        # Q scratch is reused. Routing gradients and shared KV gradients
        # survive all four calls in the same stream.
        grad = meta.new_zeros(N + ROWS * 16 + k.size(0) * 512)
        da = torch.empty_like(a)
        for i in range(4):
            t = slice(i * T, (i + 1) * T)
            submit(
                FIRST_READER + i * 2 + 1,
                a[:, t],
                k,
                v,
                meta[:, t],
                par,
                first,
                saved[i],
                work,
                head[:, t],
                dy[:, t].contiguous(),
                dh[:, t].contiguous(),
                da[:, t],
                grad,
            )
        dkv = grad[N + ROWS * 16 :].view(-1, 512)[ctx.pad :].bfloat16()
        rest = grad[N : N + ROWS * 16].view(ROWS, 16)
        dr = rest.sum(0)
        return (
            da,
            dkv,
            None,
            rest[None, :, :4].contiguous(),
            dr[4:8].clone(),
            dr[8:12].clone(),
            None,
            None,
        )


def read(m, h, a, kv, chosen, conf, tape):
    y, head = Matrix.apply(a, kv, chosen, conf, m.cold, m.offset, m, tape)
    if tape.matrix_replay == "direct":
        from .queued import combine

        return combine(m, h, y, head, not tape.block)
    return m.combine(h, y, head)


class EncodeTile(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keys, history, ask, coef):
        keys = keys.contiguous()
        if (
            keys.shape != (1, ROWS, 288)
            or history.shape != (1, ROWS, 96)
            or ask.shape != history.shape
            or coef.numel() != 192
            or any(x.dtype != torch.float32 for x in (keys, history, ask, coef))
        ):
            raise ValueError("invalid U4 encoding inputs")
        table = keys.new_empty((2 * ROWS, 240))
        query = keys.new_empty((1, ROWS, 96))
        b = keys.new_empty((2, ROWS))
        q = keys.new_empty((ROWS, 8))
        launch(
            "encode_u4",
            (keys, history.contiguous(), ask.contiguous(), coef, table, query, b, q),
            ROWS,
        )
        ctx.mark_non_differentiable(b, q)
        ctx.save_for_backward(keys)
        return table, query, b, q

    @staticmethod
    def backward(ctx, dt, dq, _b, _q):
        (keys,) = ctx.saved_tensors
        dx = torch.empty_like(keys)
        dh = torch.empty_like(dq, memory_format=torch.contiguous_format)
        da = torch.empty_like(dh)
        launch(
            "encode_grad", (keys, dt.contiguous(), dq.contiguous(), dx, dh, da), ROWS
        )
        return dx, dh, da, None


class DirectMatch(torch.autograd.Function):
    """Use chronological IDs in the BF16 history and write its FP32 adjoint
    directly on the training stream. Every read targets a strictly older tile
    or an earlier row in the active tile.
    """

    @staticmethod
    def forward(ctx, table, ids, bank, start, saved=None):
        past, adj = bank
        current = table[:ROWS].bfloat16()

        ctx.flag = (1 << 31) | start
        ctx.save_for_backward(table, ids, past, current)
        ctx.adj = adj
        if saved is not None:
            return saved
        out = table.new_empty((1, ROWS, 4, 64))
        launch("match_slots", (table, ids, out, out, past, current), ROWS, ctx.flag)
        return out

    @staticmethod
    def backward(ctx, dy):
        table, ids, past, current = ctx.saved_tensors
        dx = torch.zeros_like(table)
        launch(
            "match_deriv",
            (table, ids, dx, dy.contiguous(), past, current, ctx.adj),
            ROWS,
            ctx.flag,
        )
        return dx, None, None, None, None


def ordinals(tape, host, ticket, block, start):
    import tape53

    torch.npu.set_device(tape.tau.device)
    if block not in tape.addresses:
        tape.addresses[block] = np.empty((tape.length, 3), np.int32)
        tape.queue[block] = np.zeros(81920 + 16384 + 2 * (tape.length + ROWS), np.int32)
    addr = tape.addresses[block]
    out = torch.empty((1, ROWS, 64), dtype=torch.int32, pin_memory=True)
    ticket.synchronize()
    addr[start : start + ROWS] = host.numpy()
    if tape53.linked_ordinal()(
        addr.ctypes.data, tape.queue[block].ctypes.data, out.data_ptr(), start, ROWS
    ):
        raise ValueError("bad address")
    return out


def prepare(tape, m, keys, history, ask):
    """Encode now. A single tile routes on device. Longer histories keep
    one ordinal queue on the host through the entire sequence.
    """
    table, query, b, q = EncodeTile.apply(keys, history, ask, coeff(m.lo, m.hi))
    tape.put("code", table[:ROWS])
    if tape.length == ROWS:
        ids = keys.new_empty((1, ROWS, 64))
        for step in (4, 3, 2, 1):
            launch("u4_route", (b, q, ids), ROWS, step)
        return table, query, ids, None
    if tape.reverse:
        return table, query, None, None
    wr = torch.stack((b[0], b[1], q[:, 1]), -1).int()
    host = torch.empty(wr.shape, dtype=wr.dtype, pin_memory=True)
    host.copy_(wr, non_blocking=True)
    ticket = torch.npu.current_stream().record_event()
    if getattr(tape, "direct_codes", False):
        job = tape.prepare.submit(ordinals, tape, host, ticket, tape.block, tape.s)
        return table, query, job, None
    return table, query, host, ticket


class ReplayRank(StreamRank):
    """Feed the original forward intermediates into the ordinary rank VJP."""

    @staticmethod
    def forward(ctx, dots, prior, gate, thr, ids, record):
        _, params, out, tape = record
        ctx.save_for_backward(dots, params, ids, out, tape)
        return out[:, :, :4].long(), out[:, :, 4:8], out[:, :, 8:12].long()


class FixedRank(StreamRank):
    @staticmethod
    def forward(ctx, dots, prior, gate, thr, ids, fixed):
        from .address import FusedLowerRank

        return FusedLowerRank.forward(ctx, dots, prior, gate, thr, ids, True, fixed)


def pack_history(tape, record):
    # Each assignment finishes before the caller changes the tile or block.
    from host53 import pages

    if record is not None:
        buf, event = record
        torch.npu.set_device(tape.tau.device)
        event.synchronize()
        key = tape.block, tape.s
        tape.routes[key] = buf[0].numpy()
        tape.slots[key] = buf[1].numpy().astype(np.int8)
    return pages(tape)


def select(tape, m, encoded):
    """Preserve lower-block choices in replay while recomputing their scores."""
    table, query, buf, ticket = encoded
    token = tape.block, tape.s
    fixed = None
    direct = getattr(tape, "direct_codes", False)
    if direct:
        if not tape.reverse:
            if tape.s < tape.cut:
                tape.data[token] = buf
            if tape.block and tape.s < tape.cut:
                return None, None
        job = tape.data.pop(token) if tape.reverse else buf
        ids = job.result().to(query.device, non_blocking=True).float()
    elif tape.length == ROWS:
        ids = local = buf
    else:
        if ticket is not None:
            ticket.synchronize()
        ids, local, old = tape.candidates(buf)
        if ids is None:
            return None, None
        if len(old):
            table = torch.cat((table[:ROWS], tape.get("code", old), table[ROWS:]))
    capture = (
        direct
        and tape.s < tape.cut
        and not tape.block
        and tape.replay_scores is not None
    )
    cached = tape.replay_scores.pop(tape.s) if capture and tape.reverse else None
    if cached is None and tape.length > ROWS and tape.reverse and token in tape.slots:
        fixed = tape.upload(torch.from_numpy(tape.slots[token])).long()
    dots = (
        DirectMatch.apply(
            table,
            ids,
            tape.banks[tape.block, "code"],
            tape.s,
            cached[0] if cached is not None else None,
        )
        if direct
        else ActiveMatch.apply(table, local)
    )
    prior = F.linear(query, m.query_gate, m.mix_bias)
    if capture and not tape.reverse:
        from .address import FusedLowerRank

        store = tape.replay_scores[tape.s] = []
        chosen, conf, slots = FusedLowerRank.forward(
            None, dots, prior, m.sim_gate, m.threshold, ids, True, record=store
        )
    else:
        rank = FixedRank if direct and fixed is not None else StreamRank
        if cached is not None:
            rank, fixed = ReplayRank, cached
        chosen, conf, slots = rank.apply(
            dots, prior, m.sim_gate, m.threshold, ids.float(), fixed
        )
    if direct:
        record = None
        if token not in tape.routes:
            pair = torch.stack((chosen, slots))
            buf = torch.empty(pair.shape, dtype=pair.dtype, pin_memory=True)
            buf.copy_(pair, non_blocking=True)
            record = buf, torch.npu.current_stream().record_event()
        tape.packed_pages = tape.prepare.submit(pack_history, tape, record)
    elif tape.length == ROWS:
        tape.routes[token] = chosen.detach()
    elif token not in tape.routes:
        host = torch.stack((chosen, slots)).cpu().numpy()
        tape.routes[token] = host[0]
        tape.slots[token] = host[1].astype("int8")
    return chosen, conf


class Collect(Gather):
    @staticmethod
    def forward(ctx, kv, flat, width, right):
        from .stream_bank import gather

        ctx.save_for_backward(flat, right)
        ctx.count = len(kv)
        return gather(kv, flat, width, right)


class BandCollect(torch.autograd.Function):
    """Expand only live bands. All bands update the same FP32 producer gradients."""

    @staticmethod
    def forward(ctx, kv, bands):
        from scatter57 import _submit

        outputs = []
        ctx.save_for_backward(*(t for idx, right, _ in bands for t in (idx, right)))
        for idx, right, _ in bands:
            count, width = idx.shape
            k = kv.new_empty(count, 4, width, 64)
            v = torch.empty_like(k)
            _submit("expand_part", k, v, right, idx, kv, width, count)
            outputs.extend((k, v))
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grads):
        from scatter57 import _submit

        dest = grads[0].new_zeros((ROWS, 512), dtype=torch.float32)
        saved = ctx.saved_tensors
        for i in range(0, len(grads), 2):
            idx, right = saved[i : i + 2]
            count, width = idx.shape
            _submit(
                "merge_part",
                grads[i].contiguous(),
                grads[i + 1].contiguous(),
                right,
                idx,
                dest,
                width,
                count,
            )
        return dest.bfloat16(), None


def band_attention(qq, kv, bands):
    import torch_npu
    from scatter57 import heads

    queries = heads(qq).chunk(len(bands))
    expanded = BandCollect.apply(kv, bands)
    result = []
    for j, (_, _, mask) in enumerate(bands):
        k, v = expanded[2 * j : 2 * j + 2]
        result.append(
            torch_npu.npu_fusion_attention(
                queries[j],
                k,
                v,
                4,
                "BNSD",
                atten_mask=mask,
                scale=0.125,
                keep_prob=1.0,
                sparse_mode=1,
                inner_precise=1,
            )[0]
        )
    return torch.cat(result).transpose(1, 2).contiguous()


class HeadCollect(torch.autograd.Function):
    """Expand straight to native attention order, merge shared rows in FP32."""

    @staticmethod
    def forward(ctx, kv, flat, right):
        from scatter57 import expand_heads

        idx = flat.int().contiguous()
        ctx.save_for_backward(idx, right)
        ctx.count = len(kv)
        return expand_heads(kv, idx, right)

    @staticmethod
    def backward(ctx, dk, dv):
        from scatter57 import merge_heads

        idx, right = ctx.saved_tensors
        return merge_heads(dk, dv, right, idx, ctx.count), None, None


def attention(layer, x, layout):
    import torch_npu

    from stack import linear, norm

    from .projections import READER, project

    tape, i, g = layout.tape, layout.i, layout.geom
    if tape.matrix_replay == "direct":
        from . import queued

        q, k, v = queued.project(layer, x, g.cs)
    else:
        q, k, v = project(layer, x, READER, None, g.cs)
    qc, qp = q.chunk(2, -1)
    if g.scale is not None:
        qc = qc * g.scale
    qq = torch.cat((qc, qp * g.left), -1).view(-1, 512, 256)
    kv = torch.cat((k, v), -1).reshape(ROWS, 512)
    if i == 1 and getattr(g, "bands", None):
        y = band_attention(qq, kv, g.bands)
    elif i == 1 and tape.s < getattr(tape, "cut", 0):
        y = layout.projected(qq, kv)
    else:
        tape.put(i, kv if i == 1 else kv[-64:], tail=i != 1)
        if len(g.prev):
            kv = torch.cat((tape.get(i, g.prev if i == 1 else None), kv))
        by_head = tape.matrix_replay == "direct" and tape.length == ROWS
        if by_head:
            from scatter57 import heads

            qq = heads(qq)
            kk, vv = HeadCollect.apply(kv, g.flat, g.right)
        else:
            kk, vv = Collect.apply(kv, g.flat, g.width, g.right)
        save = i != 1 and getattr(tape, "direct_codes", False) and tape.s < tape.cut
        tag = tape.s, tape.block, i
        if save and tape.reverse:
            from reuse56 import Saved

            entries = tape.windows.pop(tag)
            tape.received += sum(x.nbytes for x in entries if x.is_cpu)
            y = Saved.apply(
                qq,
                kk,
                vv,
                g.mask,
                *(x.to(qq.device, non_blocking=True) for x in entries),
            )
        else:
            y, mx, den = torch_npu.npu_fusion_attention(
                qq,
                kk,
                vv,
                4,
                "BNSD" if by_head else "BSH",
                atten_mask=g.mask,
                scale=0.125,
                keep_prob=1.0,
                sparse_mode=1,
                inner_precise=1,
            )[:3]
            if by_head:
                y = y.transpose(1, 2).contiguous()
            if save:
                # The fused gradient needs the attention output, maximum and
                # denominator. Rebuild Q/K/V with the original halo on replay.
                tape.windows[tag] = tape.host_checkpoint(y, mx, den)
    if tape.matrix_replay == "direct":
        return queued.Post.apply(
            x,
            y.view_as(x),
            layer.out.weight,
            layer.ffn,
            layer.gate.weight,
            layer.down.weight,
        )
    x = x + linear(y.view_as(x), layer.out)
    return x + linear(
        torch_npu.npu_swiglu(linear(norm(x, layer.ffn), layer.gate), dim=-1), layer.down
    )


def compose(a, b):
    n, h, d = b.shape
    if (
        n != ROWS
        or h not in (1, 4)
        or d != 96
        or a.shape != (n, h, 1)
        or b.dtype != torch.float32
        or a.dtype != b.dtype
    ):
        raise ValueError("expected 32k affine scan")
    x = torch.cat((a.expand(n, h, 8).reshape(-1), b.reshape(-1)))
    y = torch.empty_like(x)
    for stage in range(3):
        launch("stream_scan", (x, y), h, stage)
        x, y = y, x
    return x[n * h * 8 :].view_as(b)


class Inclusive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        y = compose(a, b)
        ctx.save_for_backward(a, y)
        return y

    @staticmethod
    def backward(ctx, g):
        a, y = ctx.saved_tensors
        back = F.pad(a[1:], (0, 0, 0, 0, 0, 1)).flip(0)
        grad = compose(back, g.flip(0)).flip(0)
        da = (F.pad(y[:-1], (0, 0, 0, 0, 1, 0)) * grad).sum(-1, keepdim=True)
        return da, grad
