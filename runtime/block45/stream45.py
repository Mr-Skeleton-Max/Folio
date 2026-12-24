"""One-token shallow fusion for the U4 disk stream. Prefill still runs in parallel."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from stack import norm, linear
from stream44 import LedgerMask, Stream44
from ops45 import Shallow


class Mask45(LedgerMask):
    def __init__(self, device):
        super().__init__(device)
        self.table = self.factors.view(torch.int16).numpy()
        self.times = torch.exp2(torch.arange(512)[:, None] / self.tau)
        self.scale = 1.0

    def prepare(self, pos, ids):
        if len(ids) != 1:
            return super().prepare(pos, ids)
        now = int(pos.pos[0])
        token = int(ids[0])
        phase = 511 - now % 512
        if now % 64 == 0:
            self.scale = max(1.0, math.log(len(self.live) + 64) / math.log(2048))
        when = np.append(self.live.numpy(), np.int64(now))
        raw = np.append(self.tokens.numpy(), np.int64(token))
        valid = (when > now - 64) | (raw != token)
        if len(raw) > 64 and when[-65] == now - 64:
            valid[-65] = not (raw[-64:] == raw[-65]).any()
        keep = np.flatnonzero(valid)
        self.live = torch.from_numpy(when[keep])
        self.tokens = torch.from_numpy(raw[keep])
        # Send the survivor permutation, query factors and all key factors in one transfer.
        n = len(keep)
        buf = np.empty((n + 1 + len(when), 4), np.int16)
        buf[:n].view(np.int64).reshape(-1)[:] = keep
        buf[n] = (self.times[phase] * self.scale).bfloat16().view(torch.int16).numpy()
        np.take(
            self.table, np.minimum(now + phase - when, 70000), axis=0, out=buf[n + 1 :]
        )
        t = torch.from_numpy(buf).to(self.device, non_blocking=True)
        self.keep = t[:n].view(torch.int64).flatten()
        self.left = t[n : n + 1].view(torch.bfloat16)[None, :, :, None]
        self.right = t[n + 1 :].view(torch.bfloat16)[None, :, :, None]
        self.pos = pos
        self.valid = None
        self.qscale = self.scale
        return self


class Stream45(Stream44):
    @torch.no_grad()
    def __init__(self, m, tmp, mask=True):
        super().__init__(m, tmp)
        self.shallow = Shallow(m)
        self.matrix = self.shallow.matrix
        self.incremental = False
        if mask:
            self.active = Mask45(self.dev)
        write = m.write.weight.clone()
        write[:, 224:] = 0
        self.mixweights = torch.cat([self.weights, write, m.mix.weight])
        assert self.mixweights.shape == (640, 256)

    def recall(self, token, hist):
        return self.shallow.recall(token, hist)

    def pooling(self, x, hist, mem):
        return self.shallow.pooling(x, hist, mem)

    def features(self, ids, pos):
        if len(ids) != 1:
            if self.incremental:
                self.trail = self.shallow.trail()
                self.incremental = False
            return super().features(ids, pos)
        if not self.incremental:
            if self.trail is not None:
                self.shallow.set_trail(self.trail)
            self.incremental = True
        token = int(ids[0])
        m = self.model
        x = m.net.embed.weight.narrow(0, token, 1)[None].bfloat16()
        reduced = linear(norm(x, m.unit), m.reduce)
        if self.recent is None:
            self.recent = reduced.new_zeros((1, 7, 32))
        phrase = torch.cat((self.recent, reduced), 1)
        self.recent = phrase[:, 1:]
        mixed = F.linear(phrase.view(1, 1, 256), self.mixweights)
        codes = F.normalize(mixed[:, :, :384].reshape(1, 4, 96).float(), dim=-1)
        hist = codes[:, 3:]
        mem = self.recall(token, hist)
        z = (
            x
            + mixed[:, :, 384:] * 0.04
            + linear(mem.bfloat16(), self.layers[0].read) * 0.25
        )
        self.cache[1].layout = self.active.prepare(pos, ids)
        h = self.layers[1](z, self.cache[1])
        pair = self.pooling(h, hist, mem)
        data = torch.cat((codes[:, :3].view(1, 288), pair[0]), 1).cpu().numpy()
        return h, (data[:, :288], data[:, 288:384], data[:, 384:])
