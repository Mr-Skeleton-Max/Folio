"""Joint six-layer model. Training index uses causal predecessor ranks; no dense locator."""

import numpy as np
import torch
from torch.nn import functional as F
from network import Joint, select
from tied25 import Tied25
import regions as reg


class Block33(Tied25):
    balanced = False

    def __init__(self, seed, kind):
        super().__init__(seed, kind)
        with torch.no_grad():
            self.gain.fill_(0.85)
            self.cold.fill_(-2)
            self.offset[0] = 14
        self.register_buffer("four", torch.arange(4))

    def locate(self, k, history, ask, qcpu, mode="joint"):
        # Transfer once. Integer ranking is shared with the inference engine.
        b, t, _ = k.shape
        host = (
            torch.cat([k.detach(), history.detach(), ask.detach()], 1)
            .float()
            .cpu()
            .numpy()
        )
        key, h, a = host[:, :t], host[:, t : 2 * t], host[:, 2 * t :]
        hist = np.zeros_like(h)
        hist[:, 7:] = h[:, :-7]
        q = qcpu.numpy()
        wr = reg.encode(key, hist, self.balanced)
        rd = reg.encode(key[:, q], a, self.balanced)
        raw = reg.predecessors(wr, rd, q)
        if mode == "local":
            raw[..., 2:, :] = -1
        if mode == "state":
            raw[..., :2, :] = -1
        ids = reg.unique(raw)
        ix = (np.arange(b)[:, None, None], ids.clip(min=0))
        lq, hq = reg.quant(key), reg.quant(hist)
        score = reg.scores(lq[ix], hq[ix], lq[:, q], reg.quant(a))
        if mode == "nostate":
            score = reg.scores(
                lq[ix], hq[ix], lq[:, q], np.zeros_like(a, dtype=np.int8)
            )
        score[ids < 0] = -(2**30)
        slots = reg.choose(ids, score)
        self.raw_ids = raw
        return torch.from_numpy(ids).npu(), torch.from_numpy(slots).npu()

    @staticmethod
    def quant(x):
        y = (x * reg.SCALE).round().clamp(-127, 127) / reg.SCALE
        return x + (y - x).detach()

    def route(self, h, k, history, qcpu, truth=None, mode="joint"):
        q = qcpu.npu()
        ask = self.ask25(h, q)
        ids, slots = self.locate(k, history, ask, qcpu, mode)
        safe = ids.clamp_min(0)
        quant = self.quant
        key = quant(k)
        loc = (select(key, safe) * key.index_select(1, q)[:, :, None]).sum(-1)
        old = select(quant(history), (safe - 7).clamp_min(0)) * (safe >= 7)[..., None]
        hist = (old * quant(ask)[:, :, None]).sum(-1)
        score = (48 * loc + (0 if mode == "nostate" else 12) * hist).masked_fill(
            ids < 0, -1e4
        )
        idx = slots.clamp_min(0)
        chosen = ids.gather(-1, idx).masked_fill(slots < 0, -1)
        # Keep the same integer top-four selection. Marginalize two hypotheses
        # for reading: local agreement alone, or agreement with a prior event.
        confidence = score
        if hasattr(self, "threshold") and mode not in ("nostate", "linearprior"):
            confidence = (
                48 * loc + F.softplus(18 * (hist - self.threshold))
            ).masked_fill(ids < 0, -1e4)
        conf = confidence.log_softmax(-1).gather(-1, idx) + 24 * (
            loc.gather(-1, idx) - 1
        )
        aux = {}
        if truth is not None:
            hit = ids == truth[..., None] - 1
            aux["pool"] = hit.any(-1).float().mean()
            aux["top"] = (chosen[..., 0] + 1 == truth).float().mean()
            aux["page"] = (
                ((((chosen + 1) // 4) == (truth[..., None] // 4)) & (chosen >= 0))
                .any(-1)
                .float()
                .mean()
            )
            aux["rank"] = -(score.log_softmax(-1) * hit.float()).sum(-1).mean()
            target = select(history, (truth - 8)[..., None]).squeeze(2)
            sim = ask.flatten(0, 1) @ target.flatten(0, 1).T
            aux["align"] = F.cross_entropy(
                sim * 16, torch.arange(len(sim), device=sim.device)
            )
        return chosen, conf, aux

    def bank33(self, h, raw, qcpu):
        x, a, k, v, q = self.bank(h, raw, qcpu)
        # A tied value subspace within the final attention; one residual, one FFN, one softmax.
        value = F.normalize(
            self.net.embed(raw.npu())[..., :64].float(), dim=-1
        ).bfloat16()
        return x, a, k, torch.cat((value, v[..., 64:]), -1), q

    def finish(self, x, y):
        boost = F.pad(y[:, :, 0].float() * self.gain, (0, 192))
        return Joint.finish(self, (x + boost.bfloat16()).bfloat16(), y)

    def positions(self, q, chosen, mode):
        cold = (chosen[..., None] + 1) // 4 * 4 + self.four
        valid = (chosen[..., None] >= 0) & (cold < q[None, :, None, None] - 64)
        if mode == "hot":
            valid = torch.zeros_like(valid)
        if mode == "shift":
            cold = cold - 16
            valid = valid & (cold >= 0)
        cold = cold.masked_fill(~valid, -1)
        hot = (q[:, None] + self.near)[None].expand(chosen.size(0), -1, -1)
        return torch.cat([hot, cold.flatten(2)], -1)

    def attend(self, x, a, q, loc, k, v, conf, chosen, decay=None):
        b, m = loc.shape[:2]
        if decay is None:
            d = (q[None, :, None] - loc.clamp_min(0)).clamp_min(0)
            decay = self.decay.index_select(0, d.flatten()).view(b, m, -1, 4)
        qc, qp = a.float().chunk(2, -1)
        kc, kp = k.reshape(b, m, -1, 4, 64).float().chunk(2, -1)
        scale = (((q.float() // 64 + 1) * 64).log() / 7.624618986).clamp_min(1) / 8
        s = (
            (kc * qc[:, :, None]).sum(-1) + (kp * qp[:, :, None]).sum(-1) * decay
        ) * scale[None, :, None, None]
        focus = ((chosen + 1) % 4)[..., None] == self.four
        prior = (
            self.cold
            + self.scale_conf * conf[..., None, None]
            + self.offset * focus[..., None].float()
        )
        s = torch.cat((s[:, :, :-16], s[:, :, -16:] + prior.flatten(2, 3)), 2)
        w = s.masked_fill((loc < 0)[..., None], -1e4).softmax(2)
        y = (w[..., None] * v.reshape(b, m, -1, 4, 64).float()).sum(2).bfloat16()
        return self.finish(x, y)

    def read(self, bank, chosen, conf, mode):
        x, a, k, v, q = bank
        loc = self.positions(q, chosen, mode)
        safe = loc.clamp_min(0)
        return self.attend(x, a, q, loc, select(k, safe), select(v, safe), conf, chosen)

    def forward(self, raw, qcpu, truth=None, mode="joint"):
        h, k, hist = self.features(raw)
        chosen, conf, aux = self.route(h, k, hist, qcpu, truth, mode)
        return self.read(self.bank33(h, raw, qcpu), chosen, conf, mode), chosen, aux
