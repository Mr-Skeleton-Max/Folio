"""Delay the expanded attention layout until its native backward. Never save expanded K or V."""

import torch, torch_npu
from advanced import gather


class Late(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, flat, right, mask, y, mx, den):
        ctx.save_for_backward(q, kv, flat, right, mask, y, mx, den)
        return y

    @staticmethod
    def backward(ctx, dy):
        q, kv, flat, right, mask, y, mx, den = ctx.saved_tensors
        width = right.shape[1]
        k, v = gather(kv, flat, width, right)
        dq, dk, dv, _ = torch_npu.npu_fusion_attention_grad(
            q,
            k,
            v,
            dy.contiguous(),
            4,
            "BSH",
            atten_mask=mask,
            softmax_max=mx,
            softmax_sum=den,
            attention_in=y,
            scale_value=0.125,
            keep_prob=1.0,
            sparse_mode=1,
            inner_precise=1,
        )
        del k, v
        dk = dk.view(-1, width, 4, 64)
        dk[..., 32:].mul_(right)
        rows = torch.cat((dk, dv.view_as(dk)), -1).view(-1, 512)
        del dk, dv
        dkv = torch.zeros_like(kv).index_add_(0, flat, rows)
        return dq, dkv, None, None, None, None, None, None
