"""Reuse the expensive Ledger attention, including exact native softmax statistics."""

from contextlib import contextmanager
import torch, torch_npu
from geometry53 import History, Rotate
import overlap
from plan56 import Prefetch


class Saved(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, out, mx, den):
        ctx.save_for_backward(q, k, v, mask, out, mx, den)
        return out

    @staticmethod
    def backward(ctx, dy):
        q, k, v, mask, out, mx, den = ctx.saved_tensors
        layout = "BNSD" if q.ndim == 4 else "BSH"
        dq, dk, dv, _ = torch_npu.npu_fusion_attention_grad(
            q,
            k,
            v,
            dy.contiguous(),
            4,
            layout,
            atten_mask=mask,
            softmax_max=mx,
            softmax_sum=den,
            attention_in=out,
            scale_value=0.125,
            keep_prob=1.0,
            sparse_mode=1,
            inner_precise=1,
        )
        return dq, dk, dv, None, None, None, None


class Reuse(History):
    def apply(self, q, k, v):
        t = self.tape
        if self.i != 1 or not isinstance(t, Prefetch) or t.s >= t.cut:
            return super().apply(q, k, v)
        g = self.geom
        qc, qp = Rotate.apply(q, g.cs).chunk(2, -1)
        qq = torch.cat((qc * g.scale, qp * g.left), -1).view(-1, 512, 256)
        kv = torch.cat((Rotate.apply(k, g.cs), v), -1).reshape(t.n, 512)
        return self.projected(qq, kv).view_as(q)

    def projected(self, qq, kv):
        t, g = self.tape, self.geom
        t.put(1, kv)
        if len(g.prev):
            kv = torch.cat((t.get(1, g.prev), kv), 0)
        direct = getattr(t, "matrix_replay", False) == "direct"
        if t.reverse and t.late:
            if direct:
                from kernels.ascend.train.stream_bank import HeadLate as Late
            elif hasattr(t, "banks"):
                from kernels.ascend.train.stream_bank import LedgerLate as Late
            else:
                from late56 import Late

            data = t.saved_attention.pop((t.s, t.block))
            t.received += sum(x.nbytes for x in data if x.is_cpu)
            return Late.apply(
                qq,
                kv,
                g.flat,
                g.right,
                g.mask,
                *(x.to(qq.device, non_blocking=True) for x in data),
            )
        # For the 31 prefix tiles at 1M, use the same per-head layout as
        # backward. Only the short query and output need a transpose.
        head_major = direct and not t.reverse
        if head_major:
            import scatter57

            kk, vv = scatter57.expand_heads(kv, g.flat.int().contiguous(), g.right)
        elif hasattr(t, "banks") and not t.reverse:
            from kernels.ascend.train.stream_bank import gather

            kk, vv = gather(kv, g.flat, g.width, g.right)
        else:
            rows = kv.index_select(0, g.flat).view(-1, g.width, 4, 128)
            kc, kp, val = rows.split((32, 32, 64), -1)
            kk = torch.cat((kc, kp * g.right), -1).view(-1, g.width, 256)
            vv = val.contiguous().view(-1, g.width, 256)
        tag = (t.s, t.block)
        if t.reverse:
            data = t.saved_attention.pop(tag)
            y = Saved.apply(
                qq, kk, vv, g.mask, *(x.to(qq.device, non_blocking=True) for x in data)
            )
            t.received += sum(x.nbytes for x in data if x.is_cpu)
        else:
            if not hasattr(t, "saved_attention"):
                t.saved_attention = {}
                t.saved_size = 0
            y, mx, den = torch_npu.npu_fusion_attention(
                scatter57.heads(qq) if head_major else qq,
                kk,
                vv,
                4,
                "BNSD" if head_major else "BSH",
                atten_mask=g.mask,
                scale=0.125,
                keep_prob=1.0,
                sparse_mode=1,
                inner_precise=1,
            )[:3]
            if head_major:
                y = y.transpose(1, 2).reshape_as(qq)
            data = []
            for src in (y, mx, den):
                dest = t.checkpoint(src)
                t.saved_size += dest.nbytes
                data.append(dest)
            t.saved_attention[tag] = data
        return y


@contextmanager
def reuse(enabled):
    prev = overlap.History
    try:
        if enabled:
            overlap.History = Reuse
        yield
    finally:
        overlap.History = prev
