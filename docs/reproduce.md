# Reproducing Folio v1

The paper uses two six-layer blocks with a shared vocabulary embedding and a continuous residual. Each block maintains per-token-type state, builds addresses from recent content and recurrent history, and reads sparse pages after three local layers. The numbered source directories keep the original import layout. U4 and identity label the four-token address and continuous connection in the code.

| Question | Entry point | Evidence |
|---|---|---|
| How are addresses chosen? | [Selector](../runtime/block42/model42.py) and [two-block model](../runtime/block51/residual51.py) | Sections 3 and 4 |
| What constitutes a correct answer? | [Sampler](../runtime/block35/data35.py) and [scoring](../runtime/block35/eval35.py) | Table 2 |
| Where do the KV rows live? | [Stream](../runtime/block53/stream53.py) and [file layout](../runtime/block33/store33.py) | Sections 3.3 and 5 |
| How do gradients cross chunks? | [Backward pass](../runtime/block57/engine57.py) | Appendix G |
| How do the systems compare? | [Matched inputs](../paper/data/74_steps.csv) and [SSD measurements](../paper/data/70_intervals.json) | Tables 12 and 14 |

## Backends

For the CUDA and MPS implementations, see the [kernel guide](../runtime/kernels/README.md) and [validation results](backends.md). The commands below reproduce the Ascend experiments.

## Environment

Use a Linux Arm64 Ascend host with a 910B3, the matching driver and CANN toolkit, PyTorch and torch_npu (the training host used PyTorch 2.1.0), NumPy, Python 3.10, CMake, GCC and G++. Load the vendor environment first. The build uses ASCEND_HOME_PATH, the Ascend C compiler, PyTorch headers and the C++ ABI of the installed framework. Run from a fresh checkout. Use a separate checkout for scratch training to avoid collisions with downloaded weights.

```bash
python3 -m pip install huggingface_hub
python3 fetch.py all
cd runtime
source env.sh
bash build.sh
python block60/verify.py block60/data
cmp block60/data/verified.sha256 block60/train.sha256
```

Run the following commands inside runtime with the environment loaded. Device 0 is an example. Paths in the checkpoint manifest are relative to runtime. The downloader verifies file hashes pinned in this repository. The language verifier checks per-row hashes, book separation and the concatenated training stream. The experiments operate on pretokenized IDs.

## Quality and serving

```bash
python evaluate.py 0
python block61/test61.py 0 u4
python block61/test61.py 0 full12
python block65/quality.py 0 8,4 128,4 1024,4
python block65/quality.py 0 lm
python block65/age.py 0
```

The mixed panel writes JSONL files in out/. The 64-token passage scores are 1,001 and 394 exact out of 1,024 for Folio-Mixed and Full-Mixed. For the frozen joint checkpoint, each length argument specifies the context in units of 1,024 tokens and the number of backgrounds. The language probe scores the same endings under different histories. The age intervention keeps the long input and removes selected distant reads.

For SSD tests choose a local SSD directory that supports Linux direct I/O and native asynchronous I/O, with space for the index and KV files. Set FOLIO_DEVICE to the corresponding whole device name under /sys/block for hardware counters. The original host used sda. Confirm the mount and device before timing. The temporary files are closed and discarded after each stream.

```bash
export FOLIO_SSD=/path/to/local/ssd
export FOLIO_DEVICE=sda
python kernels/ascend/ssd/measure_scan.py 0 1024
python block65/serve.py 0 full speed 1024
python block65/serve.py 0 folio free 1024
```

The [optimized SSD entry](../runtime/kernels/ascend/ssd/measure_scan.py) installs the aligned token-state scan, tiled index transaction and fused lower reader before entering the original benchmark harness. It corresponds to the SSD rows of [70_intervals.json](../paper/data/70_intervals.json). The older command `python block65/serve.py 0 folio speed 1024` selects the earlier engine recorded in [65_speed.csv](../paper/data/65_speed.csv). Keep the free-generation command on its original engine.

Use 8 in place of 1024 for a short smoke run. Speed mode feeds identical real tokens. Free mode asks sixteen questions at each length, keeping generated answers in the stream. The file traffic counters cover application reads and writes. Hardware sector counters also observe other work on the same device.

## Matched training throughput

The commands below reproduce the paper configuration. For the opt-in training kernels, including the paired full-attention control, see the [Ascend training guide](ascend-training.md).

Run jobs sequentially on the same idle device. For each length the first update warms up the implementation. The remaining three contribute to throughput. The examples run the two endpoints.

```bash
python block57/bench.py 0 fast/32768/32768/4/1024/1
python block74/full74.py 0 32
python block57/bench.py 0 fast/1048576/32768/4/1024/1
python block74/full74.py 0 1024
```

The Folio command takes a length in tokens, while the full-attention command takes units of 1,024. The other settings are a 32,768-token chunk, four updates, a starting row of 1,024 and one retained chunk. Long runs also require host RAM for the backward pass.

## From scratch

In a fresh checkout use `python3 fetch.py data` at the root and repeat the runtime environment and build steps. No model weights are downloaded by this option. The mixed trainer checks the initial parameters byte for byte. PyTorch builds can produce different initial values for the same seed. If the digest differs and you intend to run a new initialization, set `FOLIO_ALLOW_NEW_INIT=1` and record the new digest. The flag leaves input and saved-weight checks intact. Keep the output names below because the following phases check prior logs. The mixed run reads saved stage boundaries and input digests from the original two-reader control.

```bash
set -eo pipefail
mkdir -p block52/exp1/out block50/exp1/out
python -u block52/train52.py copy 0 | tee block52/exp1/copy.log
python -u block52/train52.py mixed 0 | tee block52/exp1/mixed.log
python -u block50/mixed50.py 0 copy | tee block50/exp1/full12-copy.log
python -u block50/mixed50.py 0 mixed | tee block50/exp1/full12-mixed.log
python block60/lm60.py 0 u4 scratch fresh
python block60/lm60.py 0 full12 scratch fresh
```

The language jobs each perform 40,960 updates. Use pilot in place of fresh for a four-step check in a new output directory. The original checkpoint-dependent benchmarks validate the released hashes. A newly trained file has its own digest.

## Joint training

To reproduce the paired continuation, use a fresh tree with `fetch.py data`, then `fetch.py lm` to install the frozen language weights. Build and load the runtime as above. Two devices are needed for the synchronized gates. For the final 64-step extension use the published Joint-8k checkpoint in a separate directory without a block64/long output. The input digest is pinned by block63/common63.py.

```bash
mkdir -p block62/paired/gates
python -u block62/continue62.py 0 joint paired > block62/paired/joint.log &
first=$!
python -u block62/continue62.py 1 task paired > block62/paired/task.log
wait "$first"
```

See [the extension](../runtime/block64/joint.py), [the sample order](../runtime/block64/order.json) and [the paper archive](../paper/README.md). Experimental numbers are from the original Ascend runs. The matched timings in the paper require the Ascend stack.

In a separate fresh checkout run `python3 fetch.py extension` to fetch the 8k starting weights and data. After the same environment setup and build, run `python block64/joint.py 0 long` in runtime. Use `reset` instead of `long` for the eight independent 8k language segments per update.
