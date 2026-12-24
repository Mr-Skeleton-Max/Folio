"""Gradient and causality checks for the native sparse reader and matcher."""

import argparse
from collections import defaultdict, deque

import torch

from .matching import Match
from .reader import read
from .route import latest


def compare(device, name, a, b):
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, atol=3e-5, rtol=3e-5)
    print(device, name, "max abs", [(x - y).abs().max().item() for x, y in zip(a, b)])


def reader(device, width):
    n = 71

    def tensor(*shape):
        return torch.randn(*shape).to(device).requires_grad_()

    q, k, v = tensor(n, 4, 64), tensor(113, 4, 64), tensor(113, 4, 64)
    idx = torch.randint(-24, 113, (n, width)).to(device)
    idx[0, 1:] = -1
    idx[:, 0] = 0
    dist = torch.randint(0, 2048, (n, width)).to(device)
    bias = tensor(n, width, 4)
    dy, dc = torch.randn_like(q), torch.randn_like(q[:, 0])

    def run(native):
        y, cold = read(q, k, v, idx, dist, bias, native)
        grads = torch.autograd.grad((y, cold), (q, k, v, bias), (dy, dc))
        return (y, cold, *grads)

    compare(device, f"{width} [out,remote,dq,dk,dv,dbias]", run(True), run(False))


def matcher(device):
    bank = torch.randn(95, 240).to(device).requires_grad_()
    query = torch.randn(71, 240).to(device).requires_grad_()
    ids = torch.randint(-8, 95, (71, 64), dtype=torch.int32).to(device)
    grad = torch.randn(71, 64, 4).to(device)
    actual = Match.apply(bank, query, ids)
    products = bank[ids.long().clamp_min(0)] * query[:, None]
    parts = [x.sum(-1) for x in products.split((96, 24, 24, 96), -1)]
    expected = torch.stack(parts, -1).masked_fill((ids < 0)[..., None], 0.0)

    def grads(y):
        return y, *torch.autograd.grad(y, (bank, query), grad)

    compare(device, "matcher [dots,dbank,dquery]", grads(actual), grads(expected))


def fifo(device):
    writes = torch.randint(0, 4, (1, 512), dtype=torch.int32)
    reads = torch.randint(0, 4, (1, 512), dtype=torch.int32)
    for limit in (16, 48):
        queues = defaultdict(lambda limit=limit: deque(maxlen=limit))
        expected = []
        for i in range(512):
            if i >= 66:
                queues[int(writes[0, i - 66])].appendleft(i - 66)
            row = list(queues[int(reads[0, i])])
            expected.append(row + [-1] * (limit - len(row)))
        got = latest(
            writes.to(device), reads.to(device), torch.arange(512, device=device), limit
        )
        torch.testing.assert_close(got[0].cpu(), torch.tensor(expected))
    print(device, "FIFO and 66-token publication delay OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cuda", "mps"])
    dev = p.parse_args().device
    torch.manual_seed(919)
    for width in (65, 81):
        reader(dev, width)
    matcher(dev)
    fifo(dev)
