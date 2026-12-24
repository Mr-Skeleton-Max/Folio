"""Bounded streaming U4. Batch causal prefill within one split-horizon tile."""

import math
import torch
import torch_npu
import numpy as np
from torch.nn import functional as F
from stack import linear, norm
from stream33 import LayerCache, Mask
from rotate44 import Position as Positions
from stream35 import SparseStream
from disk42 import Store42
from window44 import window
from time import perf_counter


class LedgerMask(Mask):
    def __init__(self, device):
        super().__init__()
        self.tau = 64.0 * 8.0 ** (torch.arange(4) / 3.0)
        # Beyond 70k the oldest key factor rounds to zero even in the longest head.
        self.factors = torch.exp2(
            -torch.arange(70001)[:, None].float() / self.tau
        ).bfloat16()
        self.device = device

    def prepare(self, pos, ids):
        at = pos.pos
        now = int(at[0])
        end = int(at[-1])
        origin = (now // pos.tile + 1) * pos.tile - 1
        assert end <= origin
        when = torch.cat((self.live, at))
        raw = torch.cat((self.tokens, ids))
        dev = self.device
        if len(ids) == 1:
            # All old live positions are visible for this query. Only the
            # immediately expiring position and prior copies can disappear.
            keep = (when > now - 64) | (raw != ids[0])
            if len(raw) > 64 and when[-65] == now - 64:
                keep[-65] = not bool((raw[-64:] == raw[-65]).any())
            keep = keep.nonzero().flatten()
            self.valid = None
            if now % 64 == 0:
                self.scale = max(1.0, math.log(len(self.live) + 64) / math.log(2048))
            scales = self.scale
        else:
            token, ix = raw.sort(stable=True)
            last = torch.full_like(raw, 2**60)
            last[ix[:-1]] = torch.where(token[:-1] == token[1:], when[ix[1:]], 2**60)
            last = torch.maximum(last, when + 64)
            keep = (last > end).nonzero().flatten()
            self.valid = ((when[None] > at[:, None]) | (last[None] < at[:, None]))[
                None, None
            ].to(dev, non_blocking=True)
            # Use exactly the preceding live count at each original 64-token boundary.
            limits = at[::64, None]
            live = ((when[None] < limits) & (last[None] >= limits)).sum(1)
            scales = torch.tensor(
                [max(1.0, math.log(n + 64) / math.log(2048)) for n in live.tolist()]
            ).repeat_interleave(64)[: len(at), None]
            self.scale = float(scales[-1, 0])
        self.tokens, self.live = raw[keep], when[keep]
        self.keep = keep.to(dev, non_blocking=True)
        self.left = (
            (scales * torch.exp2((origin - at[:, None]) / self.tau))
            .bfloat16()
            .to(dev, non_blocking=True)[None, :, :, None]
        )
        self.right = self.factors.index_select(0, (origin - when).clamp_max(70000)).to(
            dev, non_blocking=True
        )[None, :, :, None]
        self.pos = pos
        self.qscale = (
            scales.bfloat16().to(dev, non_blocking=True)[None, :, :, None]
            if torch.is_tensor(scales)
            else self.scale
        )
        return self


class Cache(LayerCache):
    def apply(self, q, k, v):
        layout = self.layout
        q, k = layout.pos.rotate(q), layout.pos.rotate(k)
        if self.k is not None:
            k = torch.cat((self.k, k), 1)
            v = torch.cat((self.v, v), 1)
        if layout.keep is not None:
            self.k = k.index_select(1, layout.keep)
            self.v = v.index_select(1, layout.keep)
        else:
            self.k = k[:, -64:].clone()
            self.v = v[:, -64:].clone()
        qc, qp = q.chunk(2, -1)
        if layout.keep is not None:
            qc = qc * layout.qscale
        q = torch.cat((qc, qp * layout.left), -1)
        kc, kp = k.chunk(2, -1)
        k = torch.cat((kc, kp * layout.right), -1)
        if q.size(1) > 1:
            y = torch_npu.npu_fusion_attention(
                q.view(1, -1, 256),
                k.view(1, -1, 256),
                v.view(1, -1, 256),
                4,
                "BSH",
                atten_mask=layout.valid.contiguous(),
                scale=0.125,
                keep_prob=1.0,
                sparse_mode=1,
                inner_precise=1,
            )[0]
            return y.view(1, -1, 4, 64)
        if layout.keep is None and k.size(1) == 65 and self.fused_window:
            return window(q, k, v)
        score = (q.float() * k.float()).sum(-1) * 0.125
        return (score.softmax(1)[..., None] * v.float()).sum(1, keepdim=True).bfloat16()


class Stream44(SparseStream):
    @torch.no_grad()
    def __init__(self, m, tmp, tile=512, chunk=512, fused_window=True, batch_tail=True):
        assert (
            not m.training
            and m.variant == "u4"
            and tile == 512
            and chunk in (64, 128, 256, 512)
        )
        super().__init__(m, Store42(tmp, m), tile=tile, prefetch=True)
        self.active = LedgerMask(self.dev)
        self.cache = [Cache() for _ in range(5)]
        self.chunk = chunk
        self.batch_tail = batch_tail
        for cache in self.cache:
            cache.fused_window = fused_window
        self._edge = None
        self._local = {}
        # Freeze only the serving copy's projections that always use bfloat16.
        self.weights = (
            (m.first.weight.reshape(1, 96, 8, 32) * m.support[:3, None, :, None])
            .reshape(288, 256)
            .bfloat16()
        )
        self.values = F.normalize(m.net.embed.weight[:, :64].float(), dim=-1).bfloat16()
        for layer in self.layers[1:]:
            layer.bfloat16()
        for proj in (m.mix, m.reduce, m.second, m.gate, m.write, self.layers[0].read):
            proj.bfloat16()

    def local_layout(self, pos):
        # SWA depends only on relative position inside the 512-token tile.
        idx = (int(pos.pos[0]) % self.tile, len(pos.pos), bool(self.t >= 64))
        if idx not in self._local:
            if len(self._local) > 540:
                self._local.clear()
            self._local[idx] = Mask().prepare(pos)
        a = self._local[idx]
        a.pos = pos
        return a

    def features(self, ids, pos):
        m = self.model
        x = m.net.embed(ids[None].to(self.dev)).bfloat16()
        r = linear(norm(x, m.unit), m.reduce)
        r = (
            F.pad(r, (0, 0, 7, 0))
            if self.recent is None
            else torch.cat((self.recent, r), 1)
        )
        self.recent = r[:, -7:].clone()
        phrase = (
            r.unfold(1, 8, 1).transpose(-1, -2).reshape(1, len(ids), 256).contiguous()
        )
        key = F.normalize(
            F.linear(phrase, self.weights).float().unflatten(-1, (3, 96)), dim=-1
        ).flatten(-2)
        hist = F.normalize(
            linear(F.pad(phrase[:, :, :224], (0, 32)), m.write).float(), dim=-1
        )
        self.cache[1].layout = self.active.prepare(pos, ids)
        if not hasattr(self, "matrix"):
            self.matrix = [hist.new_zeros((32000, d, 96)) for d in (4, 1)]
        mem = m.streaming(ids, hist, self.matrix)
        z = (
            x
            + linear(phrase, m.mix) * 0.04
            + linear(mem.bfloat16(), self.layers[0].read) * 0.25
        )
        h = self.layers[1](z, self.cache[1])
        history, ask, self.trail = m.stream_align(h, hist, mem, self.trail)
        return h, np.split(
            torch.cat((key, history, ask), -1)[0].cpu().numpy(), [-192, -96], axis=-1
        )

    def commit(self, data, host):
        # The host writes only completed tiles. One ordered writer owns all file cursors.
        addresses, keys, history = self.store.prepare_keys(data[0], data[1])
        # The device producer may already be one tile ahead of the writer.
        base = self.store.nkv
        for i in range(0, len(host), 64):
            ready = []
            for j in range(i, min(i + 64, len(host))):
                if len(self.queue) == 66:
                    ready.append(self.queue.popleft())
                self.queue.append(
                    (base + j, addresses[j].copy(), keys[j].copy(), history[j].copy())
                )
            if ready:
                self.store.put_many(ready)
            tile = host[i : i + 64]
            if len(tile) == 64:
                self.store.append_tile(tile)
            else:
                for row in tile:
                    self.store.append(row.tobytes())

    def drain(self):
        if self._edge is not None:
            self._edge.result()
            self._edge = None

    def close(self):
        try:
            self.drain()
        finally:
            super().close()

    def prefill(self, ids):
        at = 0
        while at < len(ids) and self.t % 64:
            self.step([int(ids[at])], False)
            at += 1
        while at + 64 <= len(ids):
            n = min(
                self.chunk, self.tile - self.t % self.tile, (len(ids) - at) // 64 * 64
            )
            self.step(ids[at : at + n], False)
            at += n
        if at < len(ids) and self.batch_tail:
            self.step(ids[at:], False)
        else:
            for v in ids[at:]:
                self.step([int(v)])
        self.drain()

    @torch.no_grad()
    def step(self, ids, decode=True):
        start = perf_counter()
        ids = torch.as_tensor(ids, dtype=torch.long).flatten()
        assert (
            len(ids) == 1
            if decode
            else (
                len(ids) == 1
                or (self.t % 64 == 0 and 1 < len(ids) <= self.tile - self.t % self.tile)
            )
        )
        pos = Positions(torch.arange(self.t, self.t + len(ids)), self.dev, self.tile)
        x, data = self.features(ids, pos)
        early = perf_counter()
        # In prefill the KV from the previous tile are available. No output queries are required.
        if decode:
            self.drain()
            job = self.pool.submit(self.index, data, decode)
        local = self.local_layout(pos)
        for i in range(2, 5):
            self.cache[i].layout = local
            x = self.layers[i](x, self.cache[i])
        layer = self.layers[-1]
        q, k, v = linear(norm(x, layer.attn), layer.qkv).view(1, -1, 3, 4, 64).unbind(2)
        q = pos.rotate(norm(q, layer.q))
        k = pos.rotate(norm(k, layer.k)).flatten(2)
        value = self.values.index_select(0, ids.to(self.dev))[None]
        v = torch.cat([value, v.flatten(2)[:, :, 64:]], -1)
        row = torch.cat((k, v), -1)
        hot = row if self.hot is None else torch.cat([self.hot, row], 1)
        self.hot = hot[:, -64:].clone()
        host = row.view(torch.int16).cpu().numpy().reshape(-1, 512)
        ready = perf_counter()
        if not decode:
            self.drain()
            self._edge = self.pool.submit(self.commit, data, host)
            self.t += len(ids)
            return
        result = job.result()
        returned = perf_counter()
        self.store.append(host[0].tobytes())
        self.t += 1
        chosen, conf, cold = result
        cold_t, chosen_t, conf_t = cold
        qpos = pos.pos.to(self.dev)
        loc = self.model.positions(qpos, chosen_t, "joint")
        kv = torch.cat((F.pad(hot, (0, 0, 65 - hot.shape[1], 0)), cold_t), 1)
        decay = torch.exp2(-(qpos - loc.clamp_min(0)).float()[..., None] / self.tau)
        k, v = kv.chunk(2, -1)
        z = self.model.attend(x, q, qpos, loc, k, v, conf_t, chosen_t, decay=decay)
        torch.npu.synchronize()
        end = perf_counter()
        return (
            z,
            chosen,
            conf,
            np.array(
                [
                    early - start,
                    ready - early,
                    returned - ready,
                    end - returned,
                    end - start,
                    self.delivered - early,
                    max(0.0, self.delivered - ready),
                ]
            )
            * 1000,
        )
