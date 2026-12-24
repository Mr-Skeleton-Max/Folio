from pathlib import Path
import hashlib, torch
from residual51 import ResidualStack

path = Path("block52/exp1/identity-mixed-final.pt")


def model(stream=False):
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "d390744c99e4d3ffcd71bad5bf16837619f5b511caffc1ff0afca2628f897f90"
    )
    net = ResidualStack("identity")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval().npu() if stream else net.npu().activate()
