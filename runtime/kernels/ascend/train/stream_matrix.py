"""Four 8k query groups over a common 32k tile and its compact history."""

from functools import lru_cache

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
            pos = tape.remap[:, :, ::4]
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
    return table, query, host, torch.npu.current_stream().record_event()


def select(tape, m, encoded):
    """Preserve lower-block choices in replay while recomputing their scores."""
    table, query, buf, ticket = encoded
    token = tape.block, tape.s
    fixed = None
    if tape.length == ROWS:
        ids = local = buf
    else:
        if ticket is not None:
            ticket.synchronize()
        ids, local, old = tape.candidates(buf)
        if ids is None:
            return None, None
        if len(old):
            table = torch.cat((table[:ROWS], tape.get("code", old), table[ROWS:]))
        if tape.reverse and token in tape.slots:
            fixed = (
                torch.from_numpy(tape.slots[token])
                .to(query.device, non_blocking=True)
                .long()
            )
    dots = ActiveMatch.apply(table, local)
    prior = F.linear(query, m.query_gate, m.mix_bias)
    chosen, conf, slots = StreamRank.apply(
        dots, prior, m.sim_gate, m.threshold, ids.float(), fixed
    )
    if tape.length == ROWS:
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


def attention(layer, x, layout):
    import torch_npu

    from stack import linear, norm

    from .projections import READER, project

    tape, i, g = layout.tape, layout.i, layout.geom
    q, k, v = project(layer, x, READER, None, g.cs)
    qc, qp = q.chunk(2, -1)
    if g.scale is not None:
        qc = qc * g.scale
    qq = torch.cat((qc, qp * g.left), -1).view(-1, 512, 256)
    kv = torch.cat((k, v), -1).reshape(ROWS, 512)
    if i == 1 and tape.s < getattr(tape, "cut", 0):
        y = layout.projected(qq, kv)
    else:
        tape.put(i, kv if i == 1 else kv[-64:], tail=i != 1)
        if len(g.prev):
            kv = torch.cat((tape.get(i, g.prev if i == 1 else None), kv))
        kk, vv = Collect.apply(kv, g.flat, g.width, g.right)
        y = torch_npu.npu_fusion_attention(
            qq,
            kk,
            vv,
            4,
            "BSH",
            atten_mask=g.mask,
            scale=0.125,
            keep_prob=1.0,
            sparse_mode=1,
            inner_precise=1,
        )[0]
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
