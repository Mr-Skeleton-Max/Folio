# Folio kernels

[Architecture](../../docs/Folio-architecture.png) · [Paper experiments](../../docs/reproduce.md) · [Port validation](../../docs/backends.md) · [Ascend training profiles](../../docs/ascend-training.md)

The two-block Folio model shares the published 156-tensor state dictionary across backends. The accelerator code is grouped by operation here. The original numbered experiment directories retain compatibility links for existing loaders and build commands. Clone with symbolic links enabled.

## Choose a backend

| Component | Ascend 910B3 | NVIDIA CUDA | Apple Silicon MPS |
|---|---|---|---|
| Two U4 blocks and shared embedding | [ResidualStack](../block51/residual51.py) | [Folio](model.py) | [Folio](model.py) |
| Token state and 24-position pooling | [state](ascend/state), [alignment](ascend/alignment) | [CUDA scan](cuda/scan.cu) | [Metal scan](mps/scan.metal) |
| Ledger attention | [split horizon](../block44/rotate44.py), CANN | [Compacted SDPA](training.py) | [Compacted SDPA](training.py) |
| Candidate lookup | [routing](ascend/routing) | [Sorted buckets](route.py) | [Sorted buckets](route.py) |
| Candidate dot products and gradients | [matching](ascend/matching) | [CUDA](cuda/matching.cu) | [Metal](mps/matching.metal) |
| Sliding window and joint reader | [window](ascend/window), [stack](ascend/stack), [8k forward](ascend/train/matrix_reader.cpp), [8k gradient](ascend/train/matrix_grad.cpp), [prefill](ascend/reader), [decode](ascend/decode) | [CUDA forward and backward](cuda/reader.cu) | [Metal forward and backward](mps/reader.metal) |
| On-device gradient updates | [8k LM training](ascend/train/deep.py), [layer queue](ascend/train/queued.py), [mixed](../block52/train52.py) | [CUDA Graph and fused AdamW](update.py) | [AdamW](update.py) |
| Dense training loss | [Ascend C](ascend/train/folio_train.cpp) | [CUDA](cuda/loss.cu) | [Metal](mps/loss.metal) |
| Long training with host-memory replay | [engine](../block57/engine57.py), [fused updates](ascend/train/stream.py), [backward](ascend/backward), [DMA](ascend/replay) | Resident training only | Resident training only |
| External index and KV | [SSD prefill](ascend/ssd), [Linux AIO](ascend/io) | [Stream](stream.py), Linux AIO or POSIX | [Stream](stream.py), POSIX |

The CUDA and Metal kernels handle 4 heads of width 64. They read 65 local rows and up to 16 remote rows, apply the age decay to the positional half of each dot product and normalize jointly. A second output carries the first head's remote contribution. The backward kernels include its gradient and accumulate gradients from repeated KV locations. Candidate matching computes three local dot products and one state dot product without expanding a query × 64 × 240 tensor. The [learned mixture and confidence](../block42/model42.py) are shared with Ascend.

## Build and run CUDA or MPS

Use a BF16-capable NVIDIA GPU with Linux, PyTorch, a matching CUDA toolkit including nvcc and a C++17 compiler, or an Apple Silicon Mac with PyTorch exposing torch.mps.compile_shader and the Xcode command line tools. The [validation notes](../../docs/backends.md) record tested versions. Run from the repository root with the appropriate PyTorch already installed.

```bash
python3 -m pip install numpy huggingface_hub
python3 fetch.py mixed
cd runtime
source env.sh
device=cuda             # use device=mps on macOS
bash build.sh "$device"
python3 -m kernels.check "$device"
python3 -m kernels.evaluate "$device" --texts 64
python3 -m kernels.train_step "$device" --length 8192
python3 -m kernels.check_stream "$device" --direct
```

The checks cover repeated rows, both attention outputs, matcher gradients, publication delay and FIFO wraparound. The evaluation uses the 1,024 held-out 8k passages with gold prefixes. The update uses shifted language tokens and leaves checkpoint files untouched. The stream check compares the final 64 queried steps of the first text with a resident forward pass. Try `--tile 253` to exercise unaligned tile boundaries.

For a smaller test use `--length 1024`. For the unfused PyTorch comparison run `python3 -m kernels.evaluate "$device" --reference --length 1024`. Resident evaluation and training hold activations on device. Use Stream for long histories. CUDA targets the visible GPU by default. Set CUDA_ARCH=sm_89 for an offline Ada build.

## Resident training

Rebuild after updating the kernels. From the repository root, fetch the published weights and PG19 data, then run the full-step benchmark. The benchmark needs only the manifest and train00.bin from the LM dataset. The standard LM fetch installs the rest of that panel as well.

```bash
python3 fetch.py mixed
python3 fetch.py lm
cd runtime
source env.sh
device=cuda              # or mps
bash build.sh "$device"
python3 -m kernels.check_training "$device"
python3 -m kernels.evaluate "$device" --training-path --texts 64
steps=20
if [ "$device" = mps ]; then steps=8; fi
for task in lm copy; do
    python3 -m kernels.train_bench "$device" --task "$task" --warmup 4 --steps "$steps" --original
    python3 -m kernels.train_bench "$device" --task "$task" --warmup 4 --steps "$steps"
done
```

[Trainer](update.py) accepts one sequence at a time. The following example uses the first training batch from the benchmark. Replace the batch with your own device-resident int64 input IDs of shape [1,T], query positions [Q] and labels [Q]. Supply only supervised positions with labels in [0,31999]. Use the standard logits interface for ignored labels, custom reductions or other losses.

```python
from types import SimpleNamespace
from kernels.evaluate import WEIGHTS
from kernels.model import load
from kernels.train_bench import inputs
from kernels.update import Trainer

device = "cuda"  # or "mps"
model = load(WEIGHTS, device)
trainer = Trainer(model, lr=1e-5)
stream = inputs(SimpleNamespace(device=device, task="lm", length=8192, steps=10, warmup=0))
for batch in stream:
    loss, grad_norm = trainer.step(batch)
```

The fast path batches the Ledger and sliding-window tiles for lengths divisible by 64 up to 8,192. It keeps the old token visible through the replacement query. Both blocks reuse the same sequence-specific layout. The state scan computes one affine summary per 16 rows, combines summaries across tiles and reverses the scan for gradients. The full-vocabulary loss takes BF16 logits and reduces in FP32. The reader still uses both the local window and the selected remote pages.

CUDA captures the forward pass, loss, backward pass, clipping and fused AdamW after two ordinary updates. Each step rebuilds the visibility map from the new input. A change in shape, a wider set of live keys or a change in learning rate switches that step to eager execution. The graph reserves extra memory. Use `Trainer(model, graph=False)` or `--eager` for a smaller CUDA memory pool. For custom optimizers or gradient accumulation, call `model.train()` followed by `model.loss(ids, query, labels).backward()` and manage the update yourself. The graph assumes stable model and optimizer storage. Recreate the trainer after replacing weights or optimizer state.

## External storage

[host/index.cpp](host/index.cpp) implements the same quantization, 66-step publication delay, three rotating local buckets, state bucket, distinct-page ranking and historical page fetch for all three backends. Stream dispatches this transaction to a worker before the three sliding-window layers. It appends BF16 KV in four-row pages. Each stream owns a private temporary directory, with two 1 GiB sparse index files and 2 KiB of KV per token across both blocks. The tail of each unfinished page stays in memory. The current port allocates a dense 32,000-entry state table per block (four 96-channel statistics and one 96-channel trace in FP32). Ledger retains live rows and the local window. The full deep KV history and index records stay in the files. Allow at least 5 GiB of free space for a 1M run. The session removes its temporary files on close.

Set FOLIO_SSD to a writable local SSD directory. The default is the current working directory on CUDA and MPS. `--direct` requests O_DIRECT and Linux native AIO on Linux or F_NOCACHE on macOS. Omit the flag for buffered POSIX access. The counters measure application page traffic. Filesystem and device caching can affect timings.

```bash
# Inside runtime, after the build above
(cd .. && python3 fetch.py joint)
python3 -m kernels.bench "$device" --direct --k 8
# Increase --k through 16, 32, 64, 128, 256, 512 or 1024.
```

Each interval feeds 256 real PG19 tokens individually after prefill. To feed model predictions back into the stream, use the token-ID API below with a nonempty prompt. The weights use the published vocabulary of 32,000 entries.

```python
from kernels.model import load
from kernels.stream import Stream

def generate(ids, folder, device="cuda", count=32):
    model = load("block64/long/step64.pt", device)
    with Stream(model, folder, direct=True) as stream:
        stream.prefill(ids[:-1])
        token = int(ids[-1])
        for _ in range(count):
            token = int(stream.step(token).argmax())
            yield token
```

## Ascend reproduction and controls

From runtime with CANN loaded, run `source env.sh` and `bash build.sh ascend`. The default `bash build.sh` keeps the same backend. Set FOLIO_SSD and FOLIO_DEVICE as described in the [reproduction guide](../../docs/reproduce.md).

| Purpose | Command inside runtime |
|---|---|
| 8k language pilot, from scratch | `FOLIO_FAST_TRAIN=3 python block60/lm60.py 0 u4 pilot-tiled pilot` |
| 8k training, mixed weights | `python -m kernels.ascend.train.bench 0 folio tiled 64` |
| 8k fused Full12 control | `python -m kernels.ascend.train.bench 0 full tiled 64` |
| Compare both reader outputs and gradients | `python -m kernels.ascend.train.probe_reader 0 --check` |
| Reader timings and CANN Cube counters | `python -m kernels.ascend.train.probe_reader 0 --profile /tmp/folio-reader-run` |
| Check exploration addresses and ranking | `python -m kernels.ascend.train.verify 0 exploration && python -m kernels.ascend.train.verify 0 rank` |
| Check 64k replay against the reference | `python -m kernels.ascend.train.stream 0 folio check 64 2` |
| Check convolution gradients and 32k routing | `python -m kernels.ascend.train.verify 0 seams` |
| Check matrix replay against the reference | `python -m kernels.ascend.train.stream 0 folio check-matrix 128 1` |
| Check direct candidate gradients, fixed slots and Ledger visibility | `python -m kernels.ascend.train.verify 0 direct` |
| Check direct replay against the reference | `python -m kernels.ascend.train.stream 0 folio check-direct 1024 1 8192` |
| Continuous training at 1M, 8 GiB history budget | `python -m kernels.ascend.train.stream 0 folio direct 1024 4 8192` |
| Prefetch checkpoints from host at 1M on the validation inputs | `python -m kernels.ascend.train.stream 0 folio direct 1024 4 8704` |
| Cache lower-block candidate scores at 1M | `python -m kernels.ascend.train.stream 0 folio direct 1024 4 11264` |
| Also keep the residuals and Ledger checkpoints on device at 1M | `python -m kernels.ascend.train.stream 0 folio direct 1024 4 13824` |
| Previous matrix replay at 1M | `python -m kernels.ascend.train.stream 0 folio matrix 1024 4 8192` |
| Earlier fused replay at 1M | `python -m kernels.ascend.train.stream 0 folio deep 1024 4` |
| Published SSD speed intervals, 8k to 1M | `python kernels/ascend/ssd/measure_scan.py 0 1024` |
| Earlier SSD path and free generation | `python block65/serve.py 0 folio free 1024` |
| Full attention speed | `python block65/serve.py 0 full speed 1024` |
| Full device-resident index control | `python kernels/ascend/resident/measure70.py` |
| Compact device directory control | `python kernels/ascend/directory/measure71.py 1024` |
| 128k precision controls | `python kernels/ascend/codec/check73.py 0 0-16 1-8 1-4` |

The [cross-tile state benchmark](../../docs/ascend-training.md#cross-tile-state-and-history-layout) compares 32k and 1M updates with the same history budget. When upgrading from `05c2cec`, rebuild with `bash kernels/ascend/train/build.sh` from `runtime`, then run `python -m kernels.ascend.train.verify 0 carry` to compare incoming and outgoing state gradients.

The [matched 8k and 32k benchmark](../../docs/ascend-training.md#continuous-32k-training) times complete optimizer steps with the resident state scan and variable-width Ledger attention. After updating from `3d01a0e`, rebuild with `bash build.sh ascend` from `runtime`. The new path uses all three updated libraries for host layout, head-major transfers and the state scan. Run `python -m kernels.ascend.train.lengths 0` on one device and add `--reverse` to swap run order.

The [head-major replay measurements](../../docs/ascend-training.md#head-major-ledger-replay) compare Ledger forward and backward kernels in `3d01a0e` with `3def1aa`.

The [prefix replay results](../../docs/ascend-training.md#prefix-replay-and-backward) cover the previous 32k–1M runs and separate memory budgets. The earlier [direct replay measurements](../../docs/ascend-training.md#direct-replay-over-continuous-sequences) compare complete updates with [matrix replay](../../docs/ascend-training.md#matrix-readers-over-continuous-sequences) at 32k through 1M. The optional final argument sets the device history budget in MiB. The engine admits complete history arrays first, then the lower reader scores, then the residual and Ledger checkpoints as space allows. It recomputes scores that do not fit and stages offloaded checkpoints through pinned host memory. The sliding-window checkpoints use host memory on the direct-code path. Rebuild the host libraries with `bash build.sh ascend` from `runtime` before using these commands. Model state, temporary buffers and active tile allocations are additional. Use `bank` for the previous activation offload policy.

For a custom training loop with the two-block Folio model, call `kernels.ascend.train.stream.backward(net, raw, None, True, 8192, matrix="direct")` between gradient clearing and clipping. It returns the loss and replay tape with gradients already accumulated. Supply a flat CPU int64 token tensor in complete 32k tiles with final routing enabled. Perform one optimizer update per sequence and release the tape before the next sequence.

Use a new directory for each reader profile. The [8k training results](../../docs/ascend-training.md) separate the 64-slot budget from the first 1,250 updates with wider candidate lists.

Build the last three controls with `bash build.sh ascend experiments`. The first two controls in that set use device 0. Their index layouts differ from the SSD path used for the main results.
