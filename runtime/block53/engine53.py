"""Public entry points for a Block52 continuous-residual pair on Ascend 910B3."""

from types import MethodType
from contextlib import contextmanager
import torch
from fast53 import optimize, contiguous_read, criterion, output
from compact53 import Frontier
from ooc53 import train_stream
from stream53 import Stream53


def accelerate(net):
    """Use with ResidualStack('identity').npu().activate(). State dict and logits are unchanged in shape."""
    if getattr(net, "_accelerated53", False):
        return net
    if net.tag != "identity" or not all(
        m.all_device and m.variant == "u4" for m in (net.lower, net.upper)
    ):
        raise ValueError("requires the activated continuous-residual U4 pair")
    optimize(net, ["match", "share"])
    net.lower.use_cold = net.upper.use_cold = True
    net._accelerated53 = True
    return net


@contextmanager
def training_head(net, full):
    if not net.training or not torch.is_grad_enabled():
        raise ValueError("use the normal logits path for evaluation")
    if net.drop_lower or net.drop_upper:
        raise ValueError("the tiled implementation requires both sparse readers")
    accelerate(net)
    pairs = [(net.lower, "read", contiguous_read), (net.upper, "combine", output)]
    if full:
        pairs.append((net.upper, "read", contiguous_read))
    saved = []
    try:
        for m, name, impl in pairs:
            saved.append((m, name, m.__dict__.get(name)))
            setattr(m, name, MethodType(impl, m))
        yield
    finally:
        for m, name, old in reversed(saved):
            if old is None:
                delattr(m, name)
            else:
                setattr(m, name, old)


def loss(net, x, q, targets, tile=512):
    """Mean CE for complete sequences up to 8K and arbitrary mixed-course queries."""
    if (
        x.ndim != 2
        or x.shape[1] % 256
        or x.shape[1] > 8192
        or q.ndim != 1
        or not len(q)
    ):
        raise ValueError(
            "expected [batch, T] with T a multiple of 256 up to 8192, and nonempty 1-D queries"
        )
    if targets.numel() != len(x) * len(q) or tile < 1:
        raise ValueError(
            "expected one target per example and query, and a positive tile size"
        )
    full = len(q) in (x.shape[1], x.shape[1] - 1) and torch.equal(
        q, torch.arange(len(q), device=q.device)
    )
    with training_head(net, full):
        return criterion(net, x, q, targets.to(net.lower.unit.device), tile)


def backward_stream(net, raw, chunk=8192, storage=Frontier, last_only=False):
    """Accumulate full-sequence gradients for one stream. Caller clips and steps once."""
    if (
        raw.device.type != "cpu"
        or raw.dtype != torch.long
        or raw.ndim != 1
        or not raw.numel()
        or chunk < 512
        or chunk % 512
        or len(raw) % chunk
    ):
        raise ValueError(
            "supply a CPU long vector with complete chunks, each a multiple of 512"
        )
    # pick44 converts absolute positions to float32 before identifying a
    # four-token page. Larger integer positions can silently alias a neighbour.
    if len(raw) > 2**24:
        raise ValueError(
            "pick44 requires exactly representable absolute positions (up to 2**24 tokens)"
        )
    if net.explore:
        raise ValueError("streaming requires the final (non-exploration) route")
    with training_head(net, True):
        return train_stream(net, raw, chunk, last_only, storage)


def disk_engine(stream_model, folder, mode="tail"):
    """Use a separate eval copy, without training activation. Close before deleting folder."""
    return Stream53(stream_model, folder).optimize(mode)
