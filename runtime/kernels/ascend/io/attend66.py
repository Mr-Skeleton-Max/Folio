"""Stripe the two largest products in Carry.attend, keeping softmax and FFN whole."""

import torch


def attend(m, h, q, position, chosen, confidence, hot, cold, tau):
    n = len(position)
    loc = m.positions(position, chosen, "joint")
    decay = torch.exp2(
        -(position[None, :, None] - loc.clamp_min(0)).float()[..., None] / tau
    )
    qc, qp = q.float().chunk(2, -1)

    def bank(u, field):
        return (
            torch.cat((hot[:, u, :, field], cold[:, u, :, field]), 2)
            .view(1, -1, 81, 4, 64)
            .float()
        )

    def score(u):
        kc, kp = bank(u, slice(0, 256)).chunk(2, -1)
        return (kc * qc[:, u, None]).sum(-1) + (kp * qp[:, u, None]).sum(-1) * decay[
            :, u
        ]

    stripes = [slice(i, i + 128) for i in range(0, n, 128)]
    scores = (
        torch.cat([score(u) for u in stripes], 1)
        * m.score_scale(position)[None, :, None, None]
    )
    scores = torch.cat(
        (scores[:, :, :-16], scores[:, :, -16:] + m.prior(chosen, confidence)), 2
    )
    weights = scores.masked_fill((loc < 0)[..., None], -1e4).softmax(2)

    def value(u):
        v = bank(u, slice(256, None))
        w = weights[:, u]
        return (w[..., None] * v).sum(2).bfloat16(), (
            w[:, :, -16:, 0, None] * v[:, :, -16:, 0]
        ).sum(2)

    y, remote = zip(*(value(u) for u in stripes))
    return m.combine(h, torch.cat(y, 1), torch.cat(remote, 1))
