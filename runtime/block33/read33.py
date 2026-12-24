"""One tied vocabulary projection. Carry the remote component of the first value
head through the final normalization without diluting its direction in the FFN."""

import torch
import torch_npu
from torch.nn import functional as F
from stack import linear, norm
from model33 import Block33


class Carry(Block33):
    def __init__(self, seed, kind):
        super().__init__(seed, kind)
        with torch.no_grad():
            self.gain.fill_(20)
            self.offset[0] = 18
            self.scale_conf[0] = 3

    fixed_reader = False

    def score_scale(self, q):
        if self.fixed_reader:
            # There are at most 65 local and 16 remote entries at every length.
            # Keep their content/position score in the same units as the routing prior.
            return torch.full_like(q, 0.125, dtype=torch.float32)
        return (((q.float() // 64 + 1) * 64).log() / 7.624618986).clamp_min(1) / 8

    def combine(self, x, y, cold):
        layer = self.net.layers[-1]
        z = x + linear(y.view_as(x), layer.out)
        f = torch_npu.npu_swiglu(linear(norm(z, layer.ffn), layer.gate), dim=-1)
        z = norm(z + linear(f, layer.down), self.net.final)
        z = z.float() + F.pad(cold * self.gain / 0.16, (0, 192))
        vocab = self.net.embed.weight
        # Projection depends only on weights. Cache the exact BF16 projection
        # for inference, invalidating on an in-place parameter update or move.
        cached = not self.training and not torch.is_grad_enabled()
        key = (id(vocab), vocab._version, vocab.device, vocab.dtype) if cached else None
        if cached and getattr(self, "_projection_key", None) == key:
            weight = self._projection
        else:
            weight = torch.cat(
                [0.16 * F.normalize(vocab[:, :64].float(), dim=-1), vocab[:, 64:]], -1
            ).bfloat16()
            if cached:
                self._projection_key, self._projection = key, weight
        return F.linear(z.bfloat16(), weight).float()

    def prior(self, chosen, conf):
        focus = ((chosen + 1) % 4)[..., None] == self.four
        return (
            self.cold
            + self.scale_conf * conf[..., None, None]
            + self.offset * focus[..., None].float()
        ).flatten(2, 3)

    def attend(self, x, a, q, loc, k, v, conf, chosen, decay=None):
        b, m = loc.shape[:2]
        if decay is None:
            dist = (q[None, :, None] - loc.clamp_min(0)).clamp_min(0)
            decay = self.decay.index_select(0, dist.flatten()).view(b, m, -1, 4)
        qc, qp = a.float().chunk(2, -1)
        kc, kp = k.reshape(b, m, -1, 4, 64).float().chunk(2, -1)
        scale = self.score_scale(q)
        scores = (
            (kc * qc[:, :, None]).sum(-1) + (kp * qp[:, :, None]).sum(-1) * decay
        ) * scale[None, :, None, None]
        scores = torch.cat(
            [scores[:, :, :-16], scores[:, :, -16:] + self.prior(chosen, conf)], 2
        )
        w = scores.masked_fill((loc < 0)[..., None], -1e4).softmax(2)
        vals = v.reshape(b, m, -1, 4, 64).float()
        y = (w[..., None] * vals).sum(2).bfloat16()
        cold = (w[:, :, -16:, 0, None] * vals[:, :, -16:, 0]).sum(2)
        return self.combine(x, y, cold)


class All(Carry):
    """Strict superset: same router and bias. All omitted positions get zero bias."""

    def read(self, bank, chosen, conf, mode):
        if mode != "joint":
            return super().read(bank, chosen, conf, mode)
        x, a, k, v, q = bank
        b, t = k.shape[:2]
        coldloc = self.positions(q, chosen, mode)[:, :, 65:]
        loc = torch.arange(t, device=x.device)
        prior = self.prior(chosen, conf) * (coldloc >= 0)[..., None]
        prior = torch.zeros(b, len(q), t, 4, device=x.device).scatter_add(
            2, coldloc.clamp_min(0)[..., None].expand(-1, -1, -1, 4), prior
        )
        dist = q[:, None] - loc
        decay = self.decay.index_select(0, dist.clamp_min(0).flatten()).view(
            len(q), t, 4
        )
        qc, qp = a.float().transpose(1, 2).chunk(2, -1)
        kc, kp = k.view(b, t, 4, 64).float().transpose(1, 2).chunk(2, -1)
        scale = self.score_scale(q)
        s = (qc @ kc.transpose(-2, -1)).permute(0, 2, 3, 1) + (
            qp @ kp.transpose(-2, -1)
        ).permute(0, 2, 3, 1) * decay
        s = s * scale[None, :, None, None] + prior
        w = s.masked_fill((dist < 0)[None, :, :, None], -1e4).softmax(2)
        vals = v.view(b, t, 4, 64).float().transpose(1, 2)
        y = (w.permute(0, 3, 1, 2) @ vals).transpose(1, 2).contiguous().bfloat16()
        cold = (w[..., 0] * (dist > 64)[None]) @ vals[:, 0]
        return self.combine(x, y, cold)


class MultiSpan(torch.nn.Module):
    """Keep one full-history phrase address, one short address, one conditional short address.
    Restrict receptive fields within the same projection. No extra query, page or index table.
    """

    def __init__(self):
        super().__init__()
        mask = torch.ones(96, 256)
        mask[16:32, :-32] = 0.0
        mask[32:48, :-64] = 0.0
        # Equalize initial output variance for 1- and 2-token views.
        mask[16:32, -32:] = 8**0.5
        mask[32:48, -64:] = 2.0
        self.register_buffer("mask", mask)

    def forward(self, weight):
        return weight * self.mask


def make(run, seed, kind):
    if run.endswith("plain"):
        # Retrain the original two-layer indexer with all other final design choices.
        family = run[:-5]
        assert family in (
            "steady",
            "wide",
            "widespan",
            "sources",
            "evidence",
            "sourcesspan",
            "evidencespan",
        )
        net = Carry(seed, kind)
        net.fixed_reader = True
        net.balanced = True if family == "steady" else "wide"
        if family.endswith("span"):
            torch.nn.utils.parametrize.register_parametrization(
                net.first, "weight", MultiSpan()
            )
        if family.startswith("evidence"):
            net.threshold = torch.nn.Parameter(torch.tensor(0.5))
        return net
    if run.removesuffix("full") in (
        "sources",
        "evidence",
        "sourcesspan",
        "evidencespan",
    ):
        base = "widespan" if "span" in run else "wide"
        net = make(base + "full" if run.endswith("full") else base, seed, kind)
        if run.startswith("evidence"):
            net.threshold = torch.nn.Parameter(torch.tensor(0.5))
        return net
    if run in ("steady", "steadyfull"):
        net = make("timesfull" if run.endswith("full") else "times", seed, kind)
        net.fixed_reader = True
        return net
    if run in ("wide", "widefull", "widespan", "widespanfull"):
        net = make("steadyfull" if run.endswith("full") else "steady", seed, kind)
        net.balanced = "wide"
        if "span" in run:
            torch.nn.utils.parametrize.register_parametrization(
                net.first, "weight", MultiSpan()
            )
        return net
    if run in ("times", "burst", "timesfull"):
        from direction33 import Directional, DirectionAll

        net = (DirectionAll if run.endswith("full") else Directional)(seed, kind)
        if run != "burst":
            from times33 import Times

            torch.manual_seed(29500 + seed)
            net.net.layers[0] = Times()
        net.balanced = True
        return net
    if run in ("even", "evenfull", "event", "eventfull"):
        if run.startswith("event"):
            from direction33 import Directional, DirectionAll

            net = (DirectionAll if run.endswith("full") else Directional)(seed, kind)
        else:
            net = (All if run.endswith("full") else Carry)(seed, kind)
        net.balanced = True
        return net
    if run in ("span", "spanfull"):
        net = (All if run == "spanfull" else Carry)(seed, kind)
        torch.nn.utils.parametrize.register_parametrization(
            net.first, "weight", MultiSpan()
        )
        return net
    if run in ("direction", "testdirection"):
        from direction33 import Directional

        return Directional(seed, kind)
    if run in ("relay", "plainrelay"):
        from relay33 import Relay33

        return Relay33(seed, kind)
    if run == "mixed":
        return Carry(seed, kind)
    cls = All if run.endswith("full") else Carry if run.endswith("carry") else Block33
    return cls(seed, kind)
