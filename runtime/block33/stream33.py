"""Single stream, tiled prefill and incremental decode. Full history lives only in Store."""

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch_npu
from torch.nn import functional as F
import delta_ascend as da
import tied25
from stack import norm, linear
from store33 import Store
import regions as reg


class Recurrent:
    def __init__(self):
        self.state = None
        self.hist = None

    def short(self, x, w):
        old = self.hist
        if old is None:
            old = x.new_zeros((1, 3, x.size(-1)))
        both = torch.cat([old, x], 1)
        self.hist = both[:, -3:].clone()
        z = both[:, : x.size(1)] * w[0].to(x.dtype)
        for i in range(1, 4):
            z = z + both[:, i : i + x.size(1)] * w[i].to(x.dtype)
        return F.silu(z)

    def delta(self, q, k, v, beta, g):
        q, k, v, beta, g = [u[0] for u in (q, k, v, beta, g)]
        t = q.shape[1]
        if self.state is None:
            self.state = k.new_zeros((4, 64, v.size(-1)))
        if t == 1:
            s = self.state * g.exp()
            self.state = s + torch.bmm(k.transpose(1, 2), (v - torch.bmm(k, s)) * beta)
            return (torch.bmm(q, self.state) * 0.125)[None]
        assert t == 64
        tri, causal, eye, _ = da.constants(64, 64, q.device, q.dtype)
        log = g.cumsum(1)
        decay = (log - log.transpose(1, 2)).clamp_max(0).exp() * causal
        solve = (
            da.unit_inverse(torch.bmm(k, k.transpose(1, 2)) * beta * tri, eye) * decay
        )
        start = log.exp()
        residual = torch.bmm(solve, (v - torch.bmm(k * start, self.state)) * beta)
        z = torch.bmm(q * start, self.state) + torch.bmm(
            torch.bmm(q, k.transpose(1, 2)) * decay, residual
        )
        self.state = self.state * log[:, -1:].exp() + torch.bmm(
            (k * (log[:, -1:] - log).exp()).transpose(1, 2), residual
        )
        return (z * 0.125)[None]


class Positions:
    def __init__(self, pos, device, tile):
        theta = pos.float()[:, None] / (1e5 ** (torch.arange(0, 32, 2) / 32))[None]
        self.c = theta.cos().bfloat16().to(device)[None, :, None]
        self.s = theta.sin().bfloat16().to(device)[None, :, None]
        self.pos = pos
        self.tile = tile

    def rotate(self, x):
        c, u, v = x.split((32, 16, 16), -1)
        return torch.cat([c, u * self.c - v * self.s, u * self.s + v * self.c], -1)


class Mask:
    """Preserve the union of the window and the latest occurrence for each token."""

    def __init__(self):
        self.live = torch.empty(0, dtype=torch.long)
        self.tokens = self.live
        self.scale = 1.0

    def prepare(self, pos, ids=None):
        at = pos.pos
        now = int(at[0])
        dev = pos.c.device
        if ids is None:
            when = torch.arange(max(0, now - 64), int(at[-1]) + 1)
            valid = (when[None] <= at[:, None]) & (when[None] + 64 >= at[:, None])
            keep = None
        else:
            when = torch.cat([self.live, at])
            raw = torch.cat([self.tokens, ids])
            sorted_ids, ix = raw.sort(stable=True)
            last = torch.full_like(raw, 2**60)
            last[ix[:-1]] = torch.where(
                sorted_ids[:-1] == sorted_ids[1:], when[ix[1:]], 2**60
            )
            last = torch.maximum(last, when + 64)
            valid = (when[None] <= at[:, None]) & (last[None] >= at[:, None])
            keep = (last > at[-1]).nonzero().flatten()
            self.tokens, self.live = raw[keep], when[keep]
            if now % 64 == 0:
                self.scale = max(
                    1.0, math.log(when.numel() - len(at) + 64) / math.log(2048)
                )
            keep = keep.to(dev)
        origin = (now // pos.tile + 1) * pos.tile - 1
        tau = 64.0 * 8.0 ** (torch.arange(4) / 3.0)
        self.keep = keep
        self.valid = (~valid)[None, None].to(dev)
        self.left = (
            (self.scale * torch.exp2((origin - at[:, None]) / tau))
            .bfloat16()
            .to(dev)[None, :, :, None]
        )
        self.right = (
            torch.exp2((when[:, None] - origin) / tau)
            .bfloat16()
            .to(dev)[None, :, :, None]
        )
        self.pos = pos
        return self


class LayerCache:
    def __init__(self):
        self.k = self.v = None

    def apply(self, q, k, v):
        layout = self.layout
        q = layout.pos.rotate(q)
        k = layout.pos.rotate(k)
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
        kc, kp = k.chunk(2, -1)
        q = torch.cat((qc * layout.scale, qp * layout.left), -1)
        k = torch.cat((kc, kp * layout.right), -1)
        if q.size(1) == 64:
            y = torch_npu.npu_fusion_attention(
                q.reshape(1, -1, 256),
                k.reshape(1, -1, 256),
                v.reshape(1, -1, 256),
                4,
                "BSH",
                atten_mask=layout.valid.contiguous(),
                scale=0.125,
                keep_prob=1.0,
                sparse_mode=1,
                inner_precise=1,
            )[0]
            return y.view(1, -1, 4, 64)
        scores = (q.float() * k.float()).sum(-1) * 0.125
        return (
            (scores.softmax(1)[..., None] * v.float()).sum(1, keepdim=True).bfloat16()
        )


class Stream:
    def __init__(self, model, store, tile=512, overlap=True, prefetch=False):
        self.model = model
        self.store = store
        self.store.balanced = model.balanced
        self.store.threshold = (
            float(model.threshold.detach().cpu())
            if hasattr(model, "threshold")
            else None
        )
        self.overlap = overlap
        self.layers = model.net.layers
        self.active = Mask()
        self.cache = [LayerCache() for _ in range(5)]
        self.gdn = [Recurrent(), Recurrent()]
        self.t = 0
        self.tile = tile
        self.prefetch = prefetch
        if prefetch:
            assert overlap
            self.pool = ThreadPoolExecutor(
                1,
                initializer=torch.npu.set_device,
                initargs=(torch.npu.current_device(),),
            )
            self.transfer_stream = torch.npu.Stream()
            try:
                self.host_buffer = torch.empty(
                    (1, 16, 512), dtype=torch.int16, pin_memory=True
                )
            except RuntimeError:
                self.host_buffer = torch.empty((1, 16, 512), dtype=torch.int16)
        else:
            self.pool = ThreadPoolExecutor(max_workers=1)
        self.queue = deque()
        self.recent = None
        self.trail = None
        self.hot = None
        self.dev = model.unit.device
        self.tau = (64.0 * 8.0 ** (torch.arange(4) / 3.0)).to(self.dev)

    def close(self):
        self.pool.shutdown()
        self.store.close()

    def features(self, ids, pos):
        m = self.model
        x = m.net.embed(ids[None].to(self.dev)).bfloat16()
        xx = norm(x, m.unit)
        r = linear(xx, m.reduce)
        r = (
            F.pad(r, (0, 0, 7, 0))
            if self.recent is None
            else torch.cat((self.recent, r), 1)
        )
        self.recent = r[:, -7:].clone()
        phrase = torch.cat([r[:, i : i + len(ids)] for i in range(8)], -1)
        key = F.normalize(linear(phrase, m.first).float(), dim=-1)
        history = F.normalize(
            linear(F.pad(phrase[:, :, :224], (0, 32)), m.write).float(), dim=-1
        )
        if hasattr(m, "mixhop"):
            if not hasattr(self, "rotation"):
                from relay33 import RotationStream

                self.rotation = RotationStream()
            group = self.rotation.prepare(ids, pos.pos, self.dev)
            h, ask = m.state(x, xx, phrase, history, self.rotation, group)
        else:
            if m.ledger:
                layout = self.active.prepare(pos, ids)
                self.cache[0].layout = self.cache[1].layout = layout
                if hasattr(m, "streaming"):
                    if not hasattr(self, "matrix"):
                        self.matrix = [
                            history.new_zeros((32000, d, 96)) for d in (4, 1)
                        ]
                    mem = m.streaming(ids, history, self.matrix)
                else:
                    mem = self.layers[0](xx, history, self.cache[0])
            else:
                with patch.object(tied25, "delta", self.gdn[0].delta):
                    mem = self.layers[0](xx, history, None)
            z = (
                x
                + linear(phrase, m.mix) * 0.04
                + linear(mem.bfloat16(), self.layers[0].read) * 0.25
            )
            if m.ledger:
                h = self.layers[1](z, self.cache[1])
            else:
                with (
                    patch.object(da, "short_conv", self.gdn[1].short),
                    patch.object(da, "delta", self.gdn[1].delta),
                ):
                    h = self.layers[1](z)
            ask = F.normalize(
                mem
                + 0.15 * F.normalize(linear(norm(h, m.unit), m.second).float(), dim=-1),
                dim=-1,
            )
        both = torch.cat([history, ask], -1)
        both = (
            F.pad(both, (0, 0, 7, 0))
            if self.trail is None
            else torch.cat([self.trail, both], 1)
        )
        self.trail = both[:, -7:].clone()
        cpu = torch.cat((key, both[:, :-7]), -1)[0].cpu().numpy()
        return h, np.split(cpu, 3, axis=-1)

    def index(self, data, decode):
        key, hist, ask = data
        if hasattr(self.store, "prepare_keys"):
            addr, lk, hk = self.store.prepare_keys(key, hist)
        else:
            addr = reg.encode(key, hist, self.model.balanced)
            lk, hk = reg.quant(key), reg.quant(hist)
        ready = []
        for i in range(len(key)):
            if len(self.queue) == 66:
                ready.append(self.queue.popleft())
            self.queue.append((self.t + i, addr[i].copy(), lk[i].copy(), hk[i].copy()))
        if ready and hasattr(self.store, "put_many"):
            self.store.put_many(ready)
        else:
            for item in ready:
                self.store.put(*item)
        if decode:
            chosen, conf, cold = self.store.search(self.t, key[-1], ask[-1])
            if self.prefetch:
                self.host_buffer.copy_(
                    torch.from_numpy(cold.view(np.int16)).view(1, 16, 512)
                )
                with torch.npu.stream(self.transfer_stream):
                    page = self.host_buffer.view(torch.bfloat16).to(
                        self.dev, non_blocking=True
                    )
                    address = (
                        torch.from_numpy(chosen)
                        .view(1, 1, 4)
                        .to(self.dev, non_blocking=True)
                    )
                    confidence = (
                        torch.from_numpy(conf)
                        .view(1, 1, 4)
                        .to(self.dev, non_blocking=True)
                    )
                    self.transfer_stream.synchronize()
                cold = (page, address, confidence)
            self.delivered = perf_counter()
            return chosen, conf, cold

    @torch.no_grad()
    def step(self, ids, decode=True):
        start = perf_counter()
        ids = torch.as_tensor(ids, dtype=torch.long).flatten()
        assert len(ids) == 1 if decode else (len(ids) == 64 and self.t % 64 == 0)
        pos = Positions(torch.arange(self.t, self.t + len(ids)), self.dev, self.tile)
        x, data = self.features(ids, pos)
        early = perf_counter()
        # In prefill the KV from the previous tile are available. No output queries are required.
        if self.overlap:
            job = self.pool.submit(self.index, data, decode)
        local = Mask().prepare(pos)
        for i in range(2, 5):
            self.cache[i].layout = local
            x = self.layers[i](x, self.cache[i])
        layer = self.layers[-1]
        q, k, v = linear(norm(x, layer.attn), layer.qkv).view(1, -1, 3, 4, 64).unbind(2)
        q = pos.rotate(norm(q, layer.q))
        k = pos.rotate(norm(k, layer.k)).flatten(2)
        value = F.normalize(
            self.model.net.embed(ids[None].to(self.dev))[..., :64].float(), dim=-1
        ).bfloat16()
        v = torch.cat([value, v.flatten(2)[:, :, 64:]], -1)
        row = torch.cat((k, v), -1)
        hot = row if self.hot is None else torch.cat([self.hot, row], 1)
        self.hot = hot[:, -64:].clone()
        host = row.view(torch.int16).cpu().numpy().reshape(-1, 512)
        ready = perf_counter()
        result = job.result() if self.overlap else self.index(data, decode)
        returned = perf_counter()
        if not decode and hasattr(self.store, "append_tile"):
            self.store.append_tile(host)
        else:
            for record in host:
                self.store.append(record.tobytes())
        self.t += len(ids)
        if not decode:
            return
        chosen, conf, cold = result
        if self.prefetch:
            cold_t, chosen_t, conf_t = cold
        else:
            chosen_t = torch.from_numpy(chosen).view(1, 1, 4).to(self.dev)
            conf_t = torch.from_numpy(conf).view(1, 1, 4).to(self.dev)
            cold_t = (
                torch.from_numpy(cold.view(np.int16))
                .view(1, 16, 512)
                .view(torch.bfloat16)
                .to(self.dev)
            )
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

    def prefill(self, ids):
        for i in range(0, len(ids) // 64 * 64, 64):
            self.step(ids[i : i + 64], False)
        for i in range(len(ids) // 64 * 64, len(ids)):
            self.step([ids[i]])
