"""Training projection, Split Horizon and window layout on the 8k path."""

from functools import lru_cache

import torch
import torch_npu
from rotate44 import coefficients
from stack import linear, norm

from .native import launch

READER, WINDOW, GLOBAL = range(3)
T = 8192


class _Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, gamma, cs, coeff, kind):
        window = kind == WINDOW
        length = raw.size(1)
        if (
            raw.shape != (1, length, 768)
            or kind not in (READER, WINDOW, GLOBAL)
            or (length != T and kind != READER)
            or not 16 <= length <= 131072
            or length % 16
            or gamma.numel() != 128
            or cs.shape != (2, length, 4, 16)
            or (
                kind != READER
                and coeff.numel() != (2 * T + (16 * 576 if window else T)) * 4
            )
            or any(a.dtype != torch.bfloat16 for a in (raw, gamma, cs, coeff))
        ):
            raise ValueError("unexpected QKV projection layout")
        q = raw.new_empty((1, length, 4, 64))
        k = raw.new_empty((16, 576, 4, 64) if window else q.shape)
        v = torch.empty_like(k)
        ctx.save_for_backward(raw, gamma, cs, coeff)
        ctx.kind = length if kind == READER else kind
        launch("pack_folio", (raw, gamma, cs, coeff, q, k, v), ctx.kind)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, w, cs, coeff = ctx.saved_tensors
        n = x.numel()
        tiles = x.size(1) // 16
        # One FP32 partial gamma gradient per 16 tokens for Q and K.
        buf = x.new_empty(n + 2 * 2 * tiles * 64)
        launch(
            "pack_folio",
            (x, w, cs, coeff, dq.contiguous(), dk.contiguous(), dv.contiguous(), buf),
            ctx.kind,
            1,
        )
        d = buf[n:].view(torch.float32).view(2, tiles, 64).sum(1).bfloat16().flatten()
        return buf[:n].view_as(x), d, None, None, None


def scales(layout):
    return torch.cat(
        (
            layout.left.flatten(),
            layout.scale.expand(-1, -1, 4, -1).reshape(-1),
            layout.right.flatten(),
        )
    )


@lru_cache(4)
def _shift(device):
    # The original tile origin is 511+512*g. Move it to 4095. For the
    # four U4 time constants, the change is an exact power of two.
    tau = torch.tensor([64.0, 128.0, 256.0, 512.0])
    a = torch.exp2(((7 - torch.arange(16))[:, None] * 512) / tau)
    b = torch.exp2((torch.arange(T)[:, None] + 1 - T // 2) / tau)
    return a.view(-1, 1, 4, 1).bfloat16().to(device), b.view(1, T, 4, 1).bfloat16().to(
        device
    )


def ledger_layout(layout):
    # Layout is a fresh, per-step shallow copy from share53.prepare.
    # Its original mask and the 64-query visibility counts stay unchanged.
    shift, right = _shift(layout.dev)
    layout.u = T
    layout.mask = layout.mask.view(1, 1, T, T)
    layout.left = (layout.left.view(-1, 512, 4, 1) * shift).view(1, T, 4, 1)
    layout.right = right
    return layout


def project(layer, x, kind, coeff, cs=None):
    raw = linear(norm(x, layer.attn), layer.qkv)
    # Cast each parameter before concatenation so fused AdamW receives
    # independent, correctly sized FP32 gradient storage.
    params = torch.cat((layer.q.bfloat16(), layer.k.bfloat16()))
    if cs is None:
        cs = coefficients(x.size(1), x.device)
    return _Packed.apply(raw, params, cs, cs if kind == READER else coeff, kind)


def block(layer, x, kind, coeff, mask, causal=False):
    q, k, v = project(layer, x, kind, coeff)
    u, n = (512, 576) if kind == WINDOW else (T, T)
    y = torch_npu.npu_fusion_attention(
        q.view(-1, u, 256),
        k.view(-1, n, 256),
        v.view(-1, n, 256),
        4,
        "BSH",
        atten_mask=mask,
        scale=0.125,
        keep_prob=1.0,
        sparse_mode=3 if causal else 1,
        inner_precise=1,
    )[0]
    x = x + linear(y.view_as(x), layer.out)
    h = torch_npu.npu_swiglu(linear(norm(x, layer.ffn), layer.gate), dim=-1)
    return x + linear(h, layer.down)
