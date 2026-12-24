"""Keep values in their native BF16 layout until the sparse backward actually runs."""

from contextlib import contextmanager
from types import MethodType
import torch
import torch.nn.functional as F
import cold53, overlap
from stack import linear, norm
from advanced import Rebuild
from match53 import lib, launch


class SavedScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, q, idx):
        ctx.save_for_backward(k, q, idx)
        return cold53.dot(k.float(), q.float(), idx)

    @staticmethod
    def backward(ctx, g):
        k, q, idx = ctx.saved_tensors
        return (
            cold53.add(k.float(), q.float(), g, idx).bfloat16(),
            cold53.pool(k.float(), g, idx).bfloat16(),
            None,
        )


class SavedValues(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, w, idx):
        ctx.save_for_backward(v, w, idx)
        return cold53.pool(v.float(), w, idx)

    @staticmethod
    def backward(ctx, g):
        v, w, idx = ctx.saved_tensors
        v = v.float()
        return cold53.add(v, g, w, idx).bfloat16(), cold53.dot(v, g, idx), None


def scores(a, k, pos, decay):
    b, m, _ = pos.shape
    assert b == 1 and a.dtype == k.dtype == torch.bfloat16
    idx = pos.view(-1, 16).float()
    pair = SavedScores.apply(k.reshape(-1, 256).contiguous(), a.reshape(-1, 256), idx)
    c, p = pair.view(b, m, 16, 4, 2).unbind(-1)
    return (c + p * decay) * 0.125, idx


def values(v, w, idx):
    b, m = w.shape[:2]
    assert v.dtype == torch.bfloat16
    weights = w.unsqueeze(-1).expand(-1, -1, -1, -1, 2).reshape(-1, 16, 8)
    return SavedValues.apply(v.reshape(-1, 256).contiguous(), weights, idx).view(
        b, m, 4, 64
    )


class SavedMatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, ids):
        b, n, d = ids.shape
        assert d == 64 and table.shape[1] == 240
        out = table.new_empty((b, n, 4, d))
        # The keys and queries are already on the model's signed 1/256 grid.
        ctx.save_for_backward((table * 256).round().to(torch.int8), ids)
        launch(lib().aclrtlaunch_match53, table, ids, out, b * n, len(table) - b * n)
        return out

    @staticmethod
    def backward(ctx, g):
        codes, ids = ctx.saved_tensors
        table = codes.float() / 256
        b, n, d = ids.shape
        recipe = torch.cat((ids.unsqueeze(-2), g), -2)
        out = torch.zeros_like(table)
        launch(
            lib().aclrtlaunch_match53_grad,
            table,
            recipe,
            out,
            b * n,
            len(table) - b * n,
        )
        return out, None


def combine(self, x, y, cold):
    layer = self.net.layers[-1]
    h = x + linear(y.view_as(x), layer.out)
    res = h + Rebuild.apply(
        norm(h, layer.ffn), layer.gate.weight.bfloat16(), layer.down.weight.bfloat16()
    )
    z = norm(res, self.net.final)
    result = (z.float() + F.pad(cold * self.gain / 0.16, (0, 192))).bfloat16()
    return (result, res) if hasattr(self, "_lower_storage54") else result


@contextmanager
def compact(net, style):
    orig = (cold53.scores, cold53.values, overlap.Match)
    old = [m.__dict__.get("combine") for m in (net.lower, net.upper)]
    try:
        if "c" in style:
            cold53.scores, cold53.values = scores, values
        if "m" in style:
            overlap.Match = SavedMatch
        if "t" in style:
            net.lower._lower_storage54 = True
            for m in net.lower, net.upper:
                m.combine = MethodType(combine, m)
        yield
    finally:
        cold53.scores, cold53.values, overlap.Match = orig
        if "t" in style:
            del net.lower._lower_storage54
            for m, fn in zip((net.lower, net.upper), old):
                if fn is None:
                    del m.combine
                else:
                    m.combine = fn
