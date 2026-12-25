"""8k Ascend layer submission. Keep activation storage under PyTorch ownership."""

import ctypes as C
import math
from functools import lru_cache
from pathlib import Path

import torch
from horizon import pos
from stack import norm
from torch.nn import functional as F

from . import projections as pr
from .native import _tap_kernel, kernel, launch
from .projections import _shift

L, COL, N = 8192, 256, 8192 * 256


@lru_cache(None)
def lib():
    f = C.CDLL(str(Path(__file__).with_name("libblock_queue.so"))).train_block
    f.argtypes = [C.POINTER(C.c_void_p), C.c_int, C.c_int, C.c_int, C.c_void_p]
    f.restype = C.c_int
    return f


def submit(flag, h, *args):
    # All tensors are allocated and consumed on the calling NPU stream.
    dev = args[0].device
    if (
        dev.type != "npu"
        or dev.index != torch.npu.current_device()
        or any(x.device != dev or not x.is_contiguous() for x in args)
    ):
        raise ValueError("queued layers need contiguous tensors on the current NPU")
    tmp = args[0].new_empty(64 * 1024 * 1024)
    ptrs = (C.c_void_p * (len(args) + 1))(*(x.data_ptr() for x in args), tmp.data_ptr())
    if lib()(
        ptrs,
        len(ptrs),
        h,
        flag,
        _tap_kernel() if flag >= 10 else kernel("pack_folio")[0],
    ):
        raise RuntimeError(f"Folio layer submission failed (op {flag})")


def fp(x, *shape):
    return x.new_empty(shape, dtype=torch.float)


def check(x, dt, *shape):
    if x.shape != shape or x.dtype != dt:
        raise ValueError(f"expected {shape} {dt}, got {x.shape} {x.dtype}")


def check_input(x, g, w):
    check(x, torch.bfloat16, 1, L, COL)
    check(g, torch.float32, COL)
    check(w, torch.float32, 3 * COL, COL)


def check_output(w, g, gate, down):
    h = down.size(1)
    if h not in (576, 704):
        raise ValueError("unexpected feed-forward width")
    check(w, torch.float32, COL, COL)
    check(g, torch.float32, COL)
    check(gate, torch.float32, 2 * h, COL)
    check(down, torch.float32, COL, h)
    return h


class Pre(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w):
        check_input(x, g, w)
        buf = x.new_empty(N + 3 * COL**2 + 2 * L + COL)
        raw = x.new_empty((1, L, 768))
        submit(0, 704, x, buf, g, w, raw)
        ctx.save_for_backward(x, buf)
        return raw

    @staticmethod
    def backward(ctx, dy):
        x, buf = ctx.saved_tensors
        dx = torch.empty_like(x)
        dg = fp(x, COL)
        dw = fp(x, 768, COL)
        tmp = x.new_empty(N + 3 * COL**2)
        submit(1, 704, x, buf, dy.contiguous(), dx, dg, dw, tmp)
        return dx, dg, dw


class Layer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, norm, qkv, gamma, coeff, mask, wo, g, gate, down, mode):
        check_input(x, norm, qkv)
        h = check_output(wo, g, gate, down)
        check(gamma, torch.bfloat16, 128)
        cs = pr.coefficients(L, x.device)
        u, n = (512, 576) if mode == 1 else (L, L)
        check(cs, torch.bfloat16, 2, L, 4, 16)
        if (
            mode not in (1, 2, 3)
            or mask.numel() != (2048**2 if mode == 3 else L * n)
            or mask.dtype != torch.bool
            or coeff.dtype != torch.bfloat16
            or coeff.numel() != (2 * L + L // u * n) * 4
        ):
            raise ValueError("unexpected 8k mask or Split Horizon layout")
        pre = x.new_empty(N + 3 * COL**2 + 2 * L + COL)
        raw = x.new_empty((1, L, 768))
        q, k, v = (
            x.new_empty((L, COL)),
            x.new_empty((L // u, n, COL)),
            x.new_empty((L // u, n, COL)),
        )
        post = x.new_empty(2 * N + 3 * L * h + COL**2 + 3 * COL * h + COL + 2 * L)
        saved = (
            x,
            pre,
            raw,
            gamma,
            cs,
            coeff,
            mask,
            q,
            k,
            v,
            torch.empty_like(x),
            fp(x, L, 4, 8),
            fp(x, L, 4, 8),
            post,
        )
        y = torch.empty_like(x)
        submit(
            mode * 2, h, *saved, norm, qkv, wo, g, gate, down, y, torch.empty_like(x)
        )
        ctx.save_for_backward(*saved)
        ctx.h, ctx.mode = h, mode
        return y

    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        x, h = saved[0], ctx.h
        grads = (
            fp(x, COL),
            fp(x, 768, COL),
            fp(x, COL, COL),
            fp(x, COL),
            fp(x, 2 * h, COL),
            fp(x, COL, h),
        )
        dx = torch.empty_like(x)
        buf = x.new_empty(3 * N + 2 * 2 * 512 * 64)
        tmp = x.new_empty(2 * COL * h + 3 * L * h)
        submit(
            ctx.mode * 2 + 1,
            h,
            *saved,
            dy.contiguous(),
            torch.empty_like(x),
            *grads,
            torch.empty_like(x),
            dx,
            *(torch.empty_like(t) for t in saved[7:10]),
            buf,
            tmp,
        )
        d = (
            buf[3 * N :]
            .view(torch.float32)
            .view(2, 512, 64)
            .sum(1)
            .bfloat16()
            .flatten()
        )
        return dx, *grads[:2], d, None, None, *grads[2:], None


def block(layer, x, kind, coeff, mask, causal=False):
    params = torch.cat((layer.q.bfloat16(), layer.k.bfloat16()))
    return Layer.apply(
        x,
        layer.attn,
        layer.qkv.weight,
        params,
        coeff,
        mask,
        layer.out.weight,
        layer.ffn,
        layer.gate.weight,
        layer.down.weight,
        3 if causal else kind,
    )


class Post(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, w, g, d, b):
        check(x, torch.bfloat16, 1, L, COL)
        check(a, torch.bfloat16, 1, L, COL)
        h = check_output(w, g, d, b)
        buf = x.new_empty(2 * N + 3 * L * h + COL**2 + 3 * COL * h + COL + 2 * L)
        out = torch.empty_like(x)
        tmp = torch.empty_like(x)
        submit(8, h, a, buf, x, w, g, d, b, out, tmp)
        ctx.save_for_backward(a, buf)
        ctx.h = h
        return out

    @staticmethod
    def backward(ctx, dy):
        a, buf = ctx.saved_tensors
        h = ctx.h
        dx = torch.empty_like(a)
        da = torch.empty_like(a)
        dw = fp(a, COL, COL)
        dg = fp(a, COL)
        dd = fp(a, 2 * h, COL)
        db = fp(a, COL, h)
        tmp = a.new_empty(2 * COL * h + 3 * L * h)
        submit(9, h, a, buf, dy.contiguous(), dx, da, dw, dg, dd, db, tmp)
        return dx, da, dw, dg, dd, db


def project(layer, x):
    raw = Pre.apply(x, layer.attn, layer.qkv.weight)
    params = torch.cat((layer.q.bfloat16(), layer.k.bfloat16()))
    cs = pr.coefficients(L, x.device)
    return pr._Packed.apply(raw, params, cs, cs, pr.READER)


def combine(module, x, y, cold, lower):
    a = module.net.layers[-1]
    res = Post.apply(x, y.view_as(x), a.out.weight, a.ffn, a.gate.weight, a.down.weight)
    z = norm(res, module.net.final)
    bridge = (z.float() + F.pad(cold * module.gain / 0.16, (0, 192))).bfloat16()
    return (bridge, res) if lower else bridge


class Taps(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w):
        check(x, torch.bfloat16, 1, L, COL)
        check(g, torch.float32, COL)
        check(w, torch.float32, 32, COL)
        buf = x.new_empty(COL + L * 2 + N + COL * 32)
        out = torch.empty_like(x)
        submit(10, 704, x, buf, g, w, out, x.new_empty((L + 7) * 32))
        ctx.save_for_backward(x, buf)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, buf = ctx.saved_tensors
        dx = torch.empty_like(x)
        dg = fp(x, COL)
        dw = fp(x, 32, COL)
        submit(
            11,
            704,
            x,
            buf,
            dy.contiguous(),
            dx,
            dg,
            dw,
            x.new_empty(N + (L + 7) * 32 + COL * 32),
        )
        return dx, dg, dw


class Align(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, w, b):
        check(x, torch.bfloat16, 1, L, COL)
        check(g, torch.float32, COL)
        check(w, torch.float32, 96, COL)
        check(b, torch.float32, 2, COL)
        buf = x.new_empty(COL + L * 2 + N + COL * 98)
        q = fp(x, 1, L, 96)
        a = fp(x, 1, L, 2)
        submit(12, 704, x, buf, g, w, b, q, a, x.new_empty(L * 96))
        ctx.save_for_backward(x, buf)
        return q, a

    @staticmethod
    def backward(ctx, dq, da):
        x, buf = ctx.saved_tensors
        dx = torch.empty_like(x)
        dg = fp(x, COL)
        dw = fp(x, 96, COL)
        db = fp(x, 2, COL)
        submit(
            13,
            704,
            x,
            buf,
            dq.contiguous(),
            da.contiguous(),
            dx,
            dg,
            dw,
            db,
            x.new_empty(3 * N + COL * 96),
        )
        return dx, dg, dw, db


# The occurrence permutation and adjacent equality flags are shared by
# both blocks. Reinterpret positive FP32 bit patterns for lossless ID sorting.
@lru_cache(2)
def _positions(dev):
    j = torch.arange(L, device=dev, dtype=torch.int32)
    idx = j.float()
    qmul = pos(L, 4, 64, 512)[-1][None].to(dev)
    return j + 536870912, idx, j + 64, qmul, _shift(dev)


def prepare(raw):
    t = L
    fix, idx, minend, qmul, (shift, right) = _positions(raw.device)
    order = (raw.flatten().int() * 8192 + fix).view(torch.float32).argsort()
    undo = order.float().argsort()
    tok = raw.flatten().index_select(0, order)
    same = tok[1:] == tok[:-1]
    nxt = F.pad(order[1:].int().masked_fill(~same, t), (0, 1), value=t)
    end = torch.maximum(nxt.index_select(0, undo), minend)
    mask = raw.new_empty((1, 1, t, t), dtype=torch.bool)
    launch("expire8", (end.float(), idx, mask), 8192)
    # At the first row of each 64-query tile, the visible set includes
    # that query and the surviving prefix. All 63 following positions in
    # the tile are new, so they contribute exactly 63 to its union size.
    cnt = 8192 - mask.view(128, 64, 8192)[:, 0].float().sum(-1)
    scale = (cnt.add(63).log() / math.log(2048)).clamp_min(1).view(-1, 1, 1)
    left = (qmul.view(128, 64, 4) * scale).bfloat16().view(16, 512, 4, 1) * shift
    packed = torch.cat(
        (
            left.flatten(),
            scale.bfloat16().expand(-1, 64, 4).reshape(-1),
            right.flatten(),
        )
    )
    return (mask, packed), (F.pad(same, (1, 0)).float()[:, None, None], order, undo)
