"""One causal content address, 48-entry FIFO striped across three index pages."""

import torch
from torch.nn import functional as F
import fast35
from model40 import Model as Parent
from network import select


class Model(Parent):
    def __init__(self, variant, seed=3501):
        assert variant in ("u1", "u2", "u3", "u4", "u8", "s2", "s3", "s4", "s1")
        super().__init__("equal", seed)
        self.variant = variant
        self.span = int(variant[1:])
        self.dynamic = variant.startswith("u")
        if not self.dynamic:
            del self.query_gate, self.sim_gate, self.mix_bias
            # Remove inherited one/two-token subgroups too. Every row sees the same span.
            self.first.parametrizations.weight[0].mask.fill_(1.0)
        self.support = torch.cat(
            [
                self.support[: 3 if self.dynamic else 0],
                (self.age[None] < self.span).float(),
            ],
            0,
        )

    def local_keys(self, phrase):
        bands = self.taps()[:, None, :, None]
        weights = self.first.weight.reshape(1, 96, 8, 32) * bands
        z = F.linear(phrase, weights.reshape(-1, 256).to(phrase.dtype))
        return F.normalize(
            z.float().unflatten(-1, (len(self.support), 96)), dim=-1
        ).flatten(-2)

    def addresses(self, keys, history, ask, q):
        b, t, _ = keys.shape
        quant = (keys[..., -96:] * 256).round().clamp(-127, 127)
        lo = (quant * self.lo).sum(-1)
        hi = (quant * self.hi).sum(-1).remainder(320)
        local = (lo + hi * 256).remainder(81920)
        # Causal ordinal within this bucket via sort and segmented rank.
        # Only its low residue is needed. The three pages form a FIFO of 48.
        assert t <= 8192
        pos = torch.arange(t, device=keys.device, dtype=torch.int32)
        code = local.int() * t + pos
        order = (code + 536870912).contiguous().view(torch.float32).argsort(1)
        ordered = local.gather(1, order)
        start = F.pad(ordered[:, 1:] != ordered[:, :-1], (1, 0), value=True)
        offset = torch.where(start, pos.float(), 0.0).cummax(1).values
        lane = (pos.float() - offset).remainder(3).gather(1, order.float().argsort(1))
        writes = torch.where(lane[..., None] == self.lanes, local[..., None], -1.0)
        reads = local.index_select(1, q)[..., None].expand(-1, -1, 3)

        def state(x):
            return ((x[..., 48:62] >= 0).float() * self.bits[3, :14]).sum(
                -1, keepdim=True
            )

        return (
            torch.cat([writes, state(history)], -1),
            torch.cat([reads, state(ask)], -1),
            ask[..., 48:64].unsqueeze(2),
        )

    def route40(self, keys, history, ask, q):
        with torch.no_grad():
            ids = fast35.mask_candidates(self, keys, history, ask, q)
        self.candidates = ids
        return self.score_candidates(keys, history, ask, q, ids)

    def score_candidates(self, keys, history, ask, q, ids):
        if self.dynamic:
            keys = keys[..., :-96]
        safe = ids.clamp_min(0)
        sim = (select(self.quant(history), safe) * self.quant(ask)[:, :, None]).sum(-1)
        k = keys[..., :96]
        if self.dynamic:
            # Store two 24-byte companions in the 56 unused bytes of each existing record.
            small = keys.unflatten(-1, (3, 96))[..., 1:, -24:]
            short = F.normalize(small, dim=-1) * 0.5
            k = torch.cat([k, short.flatten(-2)], -1)
        codes = self.quant(k)
        products = select(codes, safe) * codes.index_select(1, q)[:, :, None]
        loc = products[..., :96].sum(-1)
        if self.dynamic:
            sims = torch.stack(
                [
                    loc,
                    4 * products[..., 96:120].sum(-1),
                    4 * products[..., 120:].sum(-1),
                ],
                -1,
            )
            return self.rank_candidates(ids, sim, sims, ask)
        return self.select_pages(ids, sim, loc)

    def rank_candidates(self, ids, sim, sims, ask):
        prior = F.linear(self.quant(ask), self.query_gate, self.mix_bias)
        mix = (prior[:, :, None] + F.linear(sims, self.sim_gate)).softmax(-1)
        loc = (mix * sims).sum(-1)
        return self.select_pages(ids, sim, loc)

    def select_pages(self, ids, sim, loc):
        slots = fast35.pick(ids, 4 * loc.detach() + sim.detach())
        logits = (48 * loc + F.softplus(18 * (sim - self.threshold))).masked_fill(
            ids < 0, -1e4
        )
        ix = slots.clamp_min(0)
        chosen = ids.gather(-1, ix).masked_fill(slots < 0, -1)
        conf = logits.log_softmax(-1).gather(-1, ix) + 24 * (loc.gather(-1, ix) - 1)
        return chosen, conf


def enable(model, config="route"):
    fast35.enable(model, config)
    model.lanes = torch.arange(3, dtype=torch.float32, device=model.unit.device)
    model.locate35 = model.route40
    return model
