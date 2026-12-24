"""Compare training kernels against independent PyTorch operations and test graph reuse."""

import argparse

import fast35
import torch
from torch.nn import functional as F

from .evaluate import WEIGHTS, case
from .loss import criterion
from .model import load
from .scan import state
from .training import layout
from .update import Trainer


def scan_and_loss(model, device):
    # Cross tile and recursive summary boundaries, with both rare and common IDs.
    ids = torch.randint(0, 50, (1024,), device=device)
    ids[::2] = 0
    group = layout(ids)["group"]
    first = model.lower.net.layers[0]
    hist = F.normalize(
        torch.randn(1, len(ids), 96, device=device), dim=-1
    ).requires_grad_()
    first.grouped = group
    ref = fast35.scan(first, ids[None], hist)
    del first.grouped
    got = state(first, group, hist)
    grad = torch.randn_like(ref)
    params = (hist, first.rates, first.judge[0].weight)
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=1e-5)
    for a, b in zip(
        torch.autograd.grad(got, params, grad), torch.autograd.grad(ref, params, grad)
    ):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=2e-4)
    x = (torch.randn(95, 32000, device=device) * 4).bfloat16().requires_grad_()
    y = torch.randint(0, 32000, (len(x),), device=device)
    loss = criterion(x, y)
    ref = F.cross_entropy(x.float(), y)
    torch.testing.assert_close(loss, ref, atol=1e-5, rtol=1e-6)
    (a,) = torch.autograd.grad(loss, x)
    (b,) = torch.autograd.grad(ref, x)
    err = (a - b).float().norm() / b.float().norm()
    if not err < 1e-4:
        raise ValueError(f"relative cross entropy gradient error {err}")
    print(device, "state and loss gradients OK", err.item())


def replay(model):
    # Check a live graph across changes in content, label count and tile capacity.
    trainer = Trainer(model)
    p = model.lower.net.layers[1].qkv.weight
    for i in range(8):
        x, q, y = case(i)
        if i == 4:
            q, y = q[:256], y[:, :256]
        if i == 6:
            x = torch.arange(8192)[None]
        batch = tuple(a.cuda() for a in (x, q, y[0]))
        before = p.detach().clone()
        with torch.no_grad():
            expected = model.loss(*batch)
        actual, norm = trainer.step(batch)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=0.01)
        if (
            torch.equal(p, before)
            or not torch.isfinite(norm)
            or trainer.opt.state[p]["step"].item() != i + 1
        ):
            raise ValueError(f"invalid update at step {i}")
    if trainer.replays != 4:
        raise ValueError(f"unexpected graph replay count {trainer.replays}")
    print("CUDA graph updated eight batches with two eager fallbacks OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cuda", "mps"])
    dev = p.parse_args().device
    torch.manual_seed(919)
    torch.set_num_threads(2)
    net = load(WEIGHTS, dev).train()
    scan_and_loss(net, dev)
    if dev == "cuda":
        replay(net)
