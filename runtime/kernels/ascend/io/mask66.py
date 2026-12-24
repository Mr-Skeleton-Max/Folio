"""Transfer position intervals, materialize the per-query mask only on the NPU."""

import math
import torch
from stream45 import Mask45


class TileMask(Mask45):
    def prepare(self, pos, ids):
        if len(ids) == 1:
            return super().prepare(pos, ids)
        at = pos.pos
        now, end = int(at[0]), int(at[-1])
        origin = (now // pos.tile + 1) * pos.tile - 1
        assert end <= origin
        when = torch.cat((self.live, at))
        raw = torch.cat((self.tokens, ids))
        token, ix = raw.sort(stable=True)
        last = torch.full_like(raw, 2**60)
        last[ix[:-1]] = torch.where(token[:-1] == token[1:], when[ix[1:]], 2**60)
        last = torch.maximum(last, when + 64)
        keep = (last > end).nonzero().flatten()
        # Relative bounds are exact after clipping outside this tile. The
        # inclusive last query can see a key that expires at that query.
        bounds = torch.stack((when, last))
        bounds = (
            (bounds - now).clamp_(-1, len(at)).int().to(self.device, non_blocking=True)
        )
        q = torch.arange(len(at), device=self.device, dtype=torch.int32)[:, None]
        self.valid = None
        self.valid = ((bounds[0] > q) | (bounds[1] < q))[None, None]
        limits = at[::64, None]
        live = ((when[None] < limits) & (last[None] >= limits)).sum(1)
        scales = torch.tensor(
            [max(1.0, math.log(n + 64) / math.log(2048)) for n in live.tolist()]
        ).repeat_interleave(64)[: len(at), None]
        self.scale = float(scales[-1, 0])
        self.tokens, self.live = raw[keep], when[keep]
        self.keep = keep.to(self.device, non_blocking=True)
        self.left = (
            (scales * torch.exp2((origin - at[:, None]) / self.tau))
            .bfloat16()
            .to(self.device, non_blocking=True)[None, :, :, None]
        )
        self.right = self.factors.index_select(0, (origin - when).clamp_max(70000)).to(
            self.device, non_blocking=True
        )[None, :, :, None]
        self.pos = pos
        self.qscale = scales.bfloat16().to(self.device, non_blocking=True)[
            None, :, :, None
        ]
        return self
