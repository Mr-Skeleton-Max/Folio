"""Static 8k training groups submitted to the torch_npu stream in block_queue.cpp."""

import ctypes as C
from functools import lru_cache
from pathlib import Path

import torch
from fusion35 import library

from .native import kernel

# Group IDs and function signatures match train_group. All device operations
# share the active stream and borrow PyTorch-owned tensor storage.
READER, STATE, ALIGN, FEATURES, LOWER, UPPER, SCORE = range(0, 13, 2)
_NAMES = {
    READER: ("read_pack", "read_score", "read_qk", "read_split", "read_pool"),
    READER + 1: ("read_prep", "read_ds", "read_far", "read_merge"),
    STATE: (
        "state_scan",
        "unit_norm",
        "state_link",
        "moments",
        "state_features",
        "state_logit",
        "state_grad",
        "gram_grad",
    ),
    ALIGN: ("unit_norm", "moments", "state_align", "align35_forward", "align35_dw"),
    FEATURES: ("unit_norm",),
    LOWER: ("unit_norm",),
    UPPER: ("unit_norm",),
    SCORE: ("score_prepare", "score_mask", "choose64", "score_tape"),
}


@lru_cache(None)
def _dispatch():
    f = C.CDLL(str(Path(__file__).with_name("libblock_queue.so"))).train_group
    f.argtypes = [
        C.POINTER(C.c_void_p),
        C.c_int,
        C.c_int,
        C.POINTER(C.c_void_p),
        C.c_int,
    ]
    f.restype = C.c_int
    return f


@lru_cache(None)
def _kernels(op):
    names = _NAMES[op if op == READER + 1 else op & ~1]
    functions = [
        getattr(library(), "aclrtlaunch_" + name)
        if name.startswith("align35")
        else kernel(name)[0]
        for name in names
    ]
    return (C.c_void_p * len(names))(*(C.cast(f, C.c_void_p) for f in functions))


def submit(op, *args):
    dev = args[0].device
    if (
        dev.type != "npu"
        or dev.index != torch.npu.current_device()
        or any(x.device != dev or not x.is_contiguous() for x in args)
    ):
        raise ValueError(
            "8k training groups require contiguous tensors on the active NPU"
        )
    workspace = args[0].new_empty(32 * 1024 * 1024, dtype=torch.float32)
    ptrs = (C.c_void_p * (len(args) + 1))(
        *(x.data_ptr() for x in args), workspace.data_ptr()
    )
    fn = _kernels(op & 1 if 14 <= op <= 21 else op)
    if _dispatch()(ptrs, len(ptrs), op, fn, len(fn)):
        raise RuntimeError(f"8k group {op} submission failed")
