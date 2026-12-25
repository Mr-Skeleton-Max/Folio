"""Fused four-way candidate similarity, with sparse backward and no dense gather."""

from functools import lru_cache
import ctypes
from pathlib import Path
import torch
import torch.nn.functional as F
from train44 import kernels, candidates, pick, route
from fusion35 import launch


@lru_cache(None)
def lib():
    proto = kernels().aclrtlaunch_pick44
    mod = ctypes.CDLL(str(Path(__file__).parent / "ascend/libledger53.so"))
    for f in (mod.aclrtlaunch_match53, mod.aclrtlaunch_match53_grad):
        f.argtypes = proto.argtypes
        f.restype = proto.restype
    return mod


class Match(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, ids, vector=False):
        ctx.vector = vector
        b, n, d = ids.shape
        assert d == 64 and table.shape[1] == 240
        out = table.new_empty((b, n, 4, d))
        ctx.save_for_backward(table, ids)
        launch(lib().aclrtlaunch_match53, table, ids, out, b * n, len(table) - b * n)
        return out

    @staticmethod
    def backward(ctx, g):
        table, ids = ctx.saved_tensors
        b, n, d = ids.shape
        recipe = torch.cat((ids.unsqueeze(-2), g), -2)
        out = torch.zeros_like(table)
        kernel = lib().aclrtlaunch_match53_grad
        if ctx.vector:
            from vector57 import op

            kernel = op()
        launch(
            kernel,
            table,
            recipe,
            out,
            b * n,
            len(table) - b * n,
        )
        return (out, None, None)[: len(ctx.needs_input_grad)]


def match(self, keys, history, ask, q):
    b, t, _ = keys.shape
    if t > 8192 or t % 256 or (self.training and self.explore):
        return route(self, keys, history, ask, q)
    ids = candidates(self, keys, history, ask, q)
    self.candidates = ids
    am = self.quant(ask)
    small = F.normalize(keys.unflatten(-1, (3, 96))[..., 1:, -24:], dim=-1) * 0.5
    codes = self.quant(torch.cat((keys[..., :96], small.flatten(-2)), -1))
    k = torch.cat((codes, self.quant(history)), -1)
    a = torch.cat((codes.index_select(1, q), am), -1)
    fast = getattr(self, "fast_gate", None) if self.training else None
    positions = (
        ids
        if fast and b == 1
        else (ids + torch.arange(b, device=ids.device)[:, None, None] * t).masked_fill(
            ids < 0, -1
        )
    )
    table = torch.cat([k.reshape(-1, 240), a.reshape(-1, 240)], 0)
    loc, s1, s2, sim = Match.apply(
        table, positions.float().contiguous(), fast is not None
    ).unbind(2)
    sims = torch.stack((loc, 4 * s1, 4 * s2), -1)
    prior = F.linear(am, self.query_gate, self.mix_bias)
    mix = (prior[:, :, None] + (fast or F.linear)(sims, self.sim_gate)).softmax(-1)
    loc = (mix * sims).sum(-1)
    slots = pick(ids, 4 * loc.detach() + sim.detach())
    logits = (48 * loc + F.softplus(18 * (sim - self.threshold))).masked_fill(
        ids < 0, -1e4
    )
    ix = slots.clamp_min(0)
    chosen = ids.gather(-1, ix).masked_fill(slots < 0, -1)
    conf = logits.log_softmax(-1).gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
    return chosen, conf


def check():
    torch.manual_seed(545)
    for p in (0.0, 0.07, 1.0):
        b, n, r = 2, 57, 197
        table = (
            torch.randint(-127, 128, (r + b * n, 240), device="cpu").npu().float() / 256
        ).requires_grad_(True)
        ids = (
            torch.randint(0, r, (b, n, 64))
            .masked_fill(torch.rand(b, n, 64) >= p, -1)
            .npu()
        )
        ref = table[ids.clamp_min(0)] * table[r:].reshape(b, n, 1, 240)
        ref = torch.stack([t.sum(-1) for t in ref.split((96, 24, 24, 96), -1)], 2)
        ref = ref.masked_fill(ids.unsqueeze(2) < 0, 0)
        y = Match.apply(table, ids.float())
        g = torch.randn(ref.shape).npu()
        a = torch.autograd.grad(y, table, g)[0]
        z = torch.autograd.grad(ref, table, g)[0]
        print(
            "similarity",
            p,
            float((ref - y).abs().max()),
            float((a - z).abs().max()),
            flush=True,
        )
        torch.testing.assert_close(y, ref, atol=0, rtol=0)
        torch.testing.assert_close(a, z, atol=2e-5, rtol=1e-5)
