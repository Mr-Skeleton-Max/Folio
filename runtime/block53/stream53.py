"""Bounded two-store inference. Each lower prefill query runs before its own KV append."""

import numpy as np
import torch
from torch.nn import functional as F
from pathlib import Path
from stack import linear, norm
from rotate44 import Position
from link53 import Linked as Stream47
from time import perf_counter


class LowerStream(Stream47):
    skip = False

    def index(self, data, decode):
        if not self.skip:
            return super().index(data, decode)
        self.delivered = perf_counter()
        return (np.full(4, -1, np.int64), np.zeros(4, np.float32), self.empty)

    @torch.no_grad()
    def tile_read(self, ids):
        self.drain()
        t = self.t
        n = len(ids)
        assert n % 64 == 0 and n <= 512 - t % 512 and t % 64 == 0
        pos = Position(torch.arange(t, t + n), self.dev, self.tile)
        h, (keys, hist, ask) = self.features(ids, pos)
        local = self.local_layout(pos)
        for i in range(2, 5):
            self.cache[i].layout = local
            h = self.layers[i](h, self.cache[i])
        layer = self.layers[-1]
        q, k, v = linear(norm(h, layer.attn), layer.qkv).view(1, n, 3, 4, 64).unbind(2)
        q = pos.rotate(norm(q, layer.q))
        k = pos.rotate(norm(k, layer.k)).flatten(2)
        v = torch.cat(
            (
                self.values.index_select(0, ids.to(self.dev))[None],
                v.flatten(2)[:, :, 64:],
            ),
            -1,
        )
        row = torch.cat((k, v), -1)
        if self.hot is None:
            self.hot = torch.zeros_like(row[:, :64])
        # Each window ends at its own query, including for the first tile.
        hot = torch.cat((self.hot, row), 1).unfold(1, 65, 1).transpose(-1, -2)
        self.hot = row[:, -64:].clone()
        selected = np.full((n, 4), -1, np.int64)
        conf = np.zeros((n, 4), np.float32)
        pages = np.zeros((n, 16, 512), np.int16)
        if not self.skip:
            host = row.view(torch.int16).cpu().numpy()[0]
            if getattr(self, "batch", False):
                from pages53 import tiled as batch

                selected, conf, pages = batch(self, t, keys, hist, ask, host)
            else:
                addr, loc, state = self.store.prepare_keys(keys, hist)
                for j in range(64):
                    if len(self.queue) == 66:
                        self.store.put_many([self.queue.popleft()])
                    self.queue.append(
                        (t + j, addr[j].copy(), loc[j].copy(), state[j].copy())
                    )
                    sel, score, buf = self.store.search(t + j, keys[j], ask[j])
                    selected[j], conf[j] = sel, score
                    pages[j] = buf.view(np.int16).reshape(16, 512)
                    self.store.append(host[j].tobytes())
        self.t += n
        chosen = torch.from_numpy(selected).to(self.dev)[None]
        confidence = torch.from_numpy(conf).to(self.dev)[None]
        position = pos.pos.to(self.dev)
        loc = self.model.positions(position, chosen, "joint")
        decay = torch.exp2(
            -(position[None, :, None] - loc.clamp_min(0)).float()[..., None] / self.tau
        )
        cold = torch.from_numpy(pages).view(torch.bfloat16).to(self.dev)[None]
        k, v = torch.cat((hot, cold), 2).chunk(2, -1)
        return self.model.attend(
            h, q, position, loc, k, v, confidence, chosen, decay=decay
        ), selected


class UpperStream(Stream47):
    hidden_recent = None

    def features(self, ids, pos):
        fast = getattr(self, "fast", False)
        if fast and len(ids) > 1 and self.incremental:
            self.trail = self.shallow.trail()
            self.incremental = False
        if fast and len(ids) == 1:
            if not self.incremental:
                if self.trail is not None:
                    self.shallow.set_trail(self.trail)
                self.incremental = True
            m = self.model
            token = int(ids[0])
            x = m.net.embed.weight.narrow(0, token, 1)[None].bfloat16()

            def update(x, recent):
                val = linear(norm(x, m.unit), m.reduce)
                if recent is None:
                    recent = val.new_zeros((1, 7, 32))
                buf = torch.cat((recent, val), 1)
                return buf.view(1, 1, 256), buf[:, 1:]

            if hasattr(self, "table"):
                lexical = self.phrase(token)
            else:
                lexical, self.recent = update(x, self.recent)
            phrase, self.hidden_recent = update(self.bridge, self.hidden_recent)
            key = F.normalize(
                F.linear(lexical, self.weights).float().view(1, 3, 96), dim=-1
            )
            mixed = F.linear(phrase, self.mixweights[288:])
            hist = F.normalize(mixed[:, :, :96].float(), dim=-1)
            mem = self.recall(token, hist)
            z = (
                self.bridge * 0.01
                + mixed[:, :, 96:] * 0.04
                + linear(mem.bfloat16(), self.layers[0].read) * 0.25
            )
            self.cache[1].layout = self.active.prepare(pos, ids)
            h = (
                self.front.ledger(z + self.skip_res, self.cache[1])
                if hasattr(self, "front")
                else self.layers[1](z + self.skip_res, self.cache[1])
            )
            pair = self.pooling(h, hist, mem)
            data = torch.cat((key.reshape(1, 288), pair[0]), 1).cpu().numpy()
            return h, (data[:, :288], data[:, 288:384], data[:, 384:])
        m = self.model

        def phrases(x, recent):
            y = linear(norm(x, m.unit), m.reduce)
            buf = (
                F.pad(y, (0, 0, 7, 0)) if recent is None else torch.cat((recent, y), 1)
            )
            return buf.unfold(1, 8, 1).transpose(-1, -2).reshape(
                1, len(ids), 256
            ).contiguous(), buf[:, -7:].clone()

        x = m.net.embed(ids[None].to(self.dev)).bfloat16()
        lexical, self.recent = phrases(x, self.recent)
        key = F.normalize(
            F.linear(lexical, self.weights).float().unflatten(-1, (3, 96)), dim=-1
        ).flatten(-2)
        assert self.bridge.shape == x.shape
        phrase, self.hidden_recent = phrases(self.bridge, self.hidden_recent)
        hist = F.normalize(
            linear(F.pad(phrase[:, :, :224], (0, 32)), m.write).float(), dim=-1
        )
        self.cache[1].layout = self.active.prepare(pos, ids)
        mem = m.streaming(ids, hist, self.matrix)
        z = (
            self.bridge * 0.01
            + linear(phrase, m.mix) * 0.04
            + linear(mem.bfloat16(), self.layers[0].read) * 0.25
        )
        h = self.layers[1](z + self.skip_res, self.cache[1])
        history, ask, self.trail = m.stream_align(h, hist, mem, self.trail)
        data = torch.cat((key, history, ask), -1)[0].cpu().numpy()
        return h, np.split(data, [-192, -96], axis=-1)


class SharedLedger:
    def __init__(self, lower):
        self.lower = lower

    def prepare(self, pos, ids):
        assert self.lower.t == int(pos.pos[-1]) + 1
        return self.lower.active


class Stream53:
    @torch.no_grad()
    def __init__(self, model, tmp):
        self.t = 0
        for m in model.lower, model.upper:
            assert not m.training and not getattr(m, "all_device", False)
            m.stream_align = m.align
        for folder in ("lower", "upper"):
            (Path(tmp) / folder).mkdir()
        self.a = LowerStream(model.lower, str(Path(tmp) / "lower"))
        self.b = UpperStream(model.upper, str(Path(tmp) / "upper"))
        if model.drop_lower:
            self.a.skip = True
            self.a.empty = (
                torch.zeros((1, 16, 512), dtype=torch.bfloat16, device=self.a.dev),
                torch.full((1, 1, 4), -1, dtype=torch.long, device=self.a.dev),
                torch.zeros((1, 1, 4), device=self.a.dev),
            )
            self.a.store.append = lambda row: None

    def optimize(self, mode="wide"):
        use_tail = mode in ("tail", "tailflash")
        if use_tail:
            from tail53 import Tail

            for e in (self.a, self.b):
                e.front = Tail(e, 1, e is self.b)
                e.last = Tail(e, -1, e is self.b)
            mode = "flash" if mode == "tailflash" else "table"
        if mode in ("table", "flash"):
            from token53 import attach

            attach(self, mode == "flash")
            mode = "shared"
        self.a.pipelined = self.b.pipelined = use_tail or mode in ("link", "norm")
        if mode == "norm":
            self.a.stack.fuse = self.b.stack.fuse = 1
        if self.a.pipelined:
            mode = "shared"
        self.a.batch = mode != "ref"
        self.b.fast = mode in ("fast", "wide", "shared")
        if mode in ("wide", "shared"):
            self.chunk = 512
        if mode == "shared":
            self.b.active = SharedLedger(self.a)
        return self

    def close(self):
        try:
            self.a.close()
        finally:
            self.b.close()

    @torch.no_grad()
    def prefill(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long).flatten()
        i = 0
        while i < len(ids):
            if self.t % 64 or len(ids) - i < 64:
                self.step([int(ids[i])])
                i += 1
                continue
            n = min(
                getattr(self, "chunk", 64),
                512 - self.t % 512,
                (len(ids) - i) // 64 * 64,
            )
            tile = ids[i : i + n]
            (self.b.bridge, self.b.skip_res), _ = self.a.tile_read(tile)
            self.b.step(tile, False)
            self.t += n
            i += n
        self.a.drain()
        self.b.drain()
        assert self.a.t == self.b.t == self.t

    @torch.no_grad()
    def step(self, ids):
        (self.b.bridge, self.b.skip_res), self.lower_ids, _, _ = self.a.step(ids)
        out = self.b.step(ids)
        self.t += 1
        assert self.a.t == self.b.t == self.t
        return out
