"""All panels use this one frozen U4 checkpoint."""

from test61 import Path, sha, setup, ResidualStack, torch, accelerate, emit

weight = Path("block62/exp2/joint/mixed-8192.pt")
digest = "13a2b5dbc11ee130331c9efc5d464e3fe91a42a70d1857259def6bd34f7a227f"
lengths = [8, 16, 32, 64, 128, 256, 512, 1024]


def load(card):
    setup(int(card))
    assert sha(weight.read_bytes()) == digest
    net = ResidualStack("identity", 3501)
    net.load_state_dict(
        torch.load(weight, map_location="cpu", weights_only=True), strict=True
    )
    net = accelerate(net.npu().requires_grad_(False).activate())
    net.explore = 0
    net._projection_key = None
    net.eval()
    emit(weights=digest)
    return net
