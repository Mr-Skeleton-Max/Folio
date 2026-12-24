"""One real AdamW update over shifted language tokens. Leaves checkpoints unchanged."""

import argparse

import torch
from torch.nn import functional as F

from .evaluate import WEIGHTS, case
from .model import load


def run(device, length, weights):
    torch.set_num_threads(2)
    net = load(weights, device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-5, betas=(0.9, 0.95), foreach=False)
    raw, _, _ = case(0, length)
    q = torch.arange(0, length - 1, max(1, length // 512))
    target = raw[0, q + 1].to(device)
    param = net.lower.net.layers[1].qkv.weight
    before = param.detach().clone()
    out, _, _ = net(raw, q)
    loss = F.cross_entropy(out[0], target)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    for m in (net.lower, net.upper):
        for p in (
            m.first.parametrizations.weight.original,
            m.second.weight,
            m.net.layers[0].judge[0].weight,
            m.net.layers[-1].qkv.weight,
        ):
            if p.grad is None or not p.grad.abs().max().item():
                raise ValueError("missing signal in projection, write gate or reader")
    opt.step()
    if torch.equal(param, before):
        raise ValueError("unchanged weights")
    print("length", length, "loss", loss.item(), "grad norm", norm.item(), "update OK")
    if device == "cuda":
        print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cuda", "mps", "cpu"])
    p.add_argument(
        "--length", type=int, default=1024, choices=[512, 1024, 2048, 4096, 8192]
    )
    p.add_argument("--weights", default=WEIGHTS)
    args = p.parse_args()
    run(args.device, args.length, args.weights)
