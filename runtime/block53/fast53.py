"""Training optimizations for the residual pair. No weight or visibility changes."""

from types import MethodType
import torch, torch_npu
import torch.nn.functional as F
from network import select
from stack import norm, linear
from train44 import optimize as route44


def contiguous_read(self, bank, chosen, conf, mode, history=None):
    x, a, k, v, q = bank
    b, t, _ = x.shape if history is not None else k.shape
    m = len(q)
    assert mode == "joint" and self.fixed_reader and t % 64 == 0 and m in (t, t - 1)
    # Each group reads its own 64 keys plus 64 predecessors.  The mask
    # cuts this 128-column rectangle back to the exact 65-key triangle band.
    dev = k.device
    j = torch.arange(128, device=dev)
    delta = 64 + j[:64, None] - j
    hotpos = torch.arange(0, t, 64, device=dev)[:, None] + j - 64
    hotmask = ((delta < 0) | (delta > 64))[None] | (hotpos[:, None, :] < 0)
    if history is not None and history.s:
        hotmask = ((delta < 0) | (delta > 64))[None]
        ix = (hotpos + 64).flatten()
    else:
        ix = hotpos.flatten().clamp_min(0)

    def group(z):
        return z.index_select(1, ix).reshape(-1, 128, 4, 64).transpose(1, 2).float()

    aq = F.pad(a, (0, 0, 0, 0, 0, t - m)).reshape(-1, 64, 4, 64).transpose(1, 2).float()
    qc, qp = aq.chunk(2, -1)
    kc, kp = group(k).chunk(2, -1)
    decay = (
        self.decay.index_select(0, delta.flatten().clamp_min(0))
        .reshape(64, 128, 4)
        .permute(2, 0, 1)
    )
    hot = (qc @ kc.transpose(-2, -1) + (qp @ kp.transpose(-2, -1)) * decay) * 0.125
    hot = hot.reshape(b, -1, 4, 64, 128).masked_fill(hotmask[:, None], -1e4)
    hot = hot.transpose(2, 3).reshape(b, t, 4, 128)[:, :m]
    coldpos = self.positions(q, chosen, mode)[:, :, 65:]
    safe = coldpos.clamp_min(0)
    d = (q[None, :, None] - safe).clamp_min(0)
    if history is None:
        decay = self.decay.index_select(0, d.flatten()).reshape(b, m, 16, 4)
    else:
        decay = torch.exp2(-d.float()[..., None] / history.tau)
        coldpos = history.remap
    if self.use_cold:
        from cold53 import scores, values

        score, idx = scores(a, k, coldpos, decay)
    else:
        qc, qp = a.float().chunk(2, -1)
        kc, kp = select(k, safe).reshape(b, m, 16, 4, 64).float().chunk(2, -1)
        score = (
            (qc[:, :, None] * kc).sum(-1) + (qp[:, :, None] * kp).sum(-1) * decay
        ) * 0.125
    score = (score + self.prior(chosen, conf)).masked_fill(
        (coldpos < 0)[..., None], -1e4
    )
    w = torch.cat((hot, score.transpose(2, 3)), -1).softmax(-1)
    hw = (
        F.pad(w[..., :128], (0, 0, 0, 0, 0, t - m))
        .reshape(-1, 64, 4, 128)
        .transpose(1, 2)
    )
    y = (hw @ group(v)).transpose(1, 2).reshape(b, t, 4, 64)[:, :m]
    if self.use_cold:
        remote = values(v, w[..., 128:].transpose(2, 3), idx)
    else:
        val = select(v, safe).reshape(b, m, 16, 4, 64).float()
        remote = (w[..., 128:].transpose(2, 3)[..., None] * val).sum(2)
    return self.combine(x, (y + remote).bfloat16(), remote[:, :, 0])


def output(self, x, y, cold):
    layer = self.net.layers[-1]
    z = x + linear(y.view_as(x), layer.out)
    f = torch_npu.npu_swiglu(linear(norm(z, layer.ffn), layer.gate), dim=-1)
    z = norm(z + linear(f, layer.down), self.net.final)
    return (z.float() + F.pad(cold * self.gain / 0.16, (0, 192))).bfloat16()


class TokenLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, target, tile):
        # Accumulate in fp32. Keep only dX and dW for the outer backward.
        dx = torch.empty_like(x)
        dw = torch.zeros_like(w, dtype=torch.float32)
        loss = x.new_zeros((), dtype=torch.float32)
        for i in range(0, len(target), tile):
            sl = slice(i, i + tile)
            h = x[sl]
            with (
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(
                    lambda x: x.detach(), lambda x: x
                ),
            ):
                logits = F.linear(h, w.detach()).detach().requires_grad_(True)
                l = F.cross_entropy(logits.float(), target[sl], reduction="sum") / len(
                    target
                )
                dz = torch.autograd.grad(l, logits)[0]
            loss.add_(l)
            dx[sl].copy_(dz @ w)
            dw.add_(dz.T @ h)
            del logits, dz, l
        ctx.save_for_backward(dx, dw.bfloat16())
        return loss

    @staticmethod
    def backward(ctx, g):
        dx, dw = ctx.saved_tensors
        return dx * g, dw * g, None, None


def criterion(net, x, q, y, tile):
    h = net(x, q)[0].flatten(0, 1)
    v = net.upper.net.embed.weight
    w = torch.cat(
        [0.16 * F.normalize(v[:, :64].float(), dim=-1), v[:, 64:]], -1
    ).bfloat16()
    head = getattr(net, "train_head", TokenLoss)
    return head.apply(h, w, y.flatten(), tile)


def optimize(net, flags):
    for layer in net.lower, net.upper:
        if "route" in flags:
            route44(layer)
        if "match" in flags:
            from match53 import match

            route44(layer)
            layer.locate35 = MethodType(match, layer)
        if "tile" in flags and (layer is net.lower or "mixed" not in flags):
            layer.use_cold = "cold" in flags
            layer.read = MethodType(contiguous_read, layer)
    if "ce" in flags:
        net.upper.combine = MethodType(output, net.upper)
    if "share" in flags:
        from share53 import attach

        attach(net)
    return net
