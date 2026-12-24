# CUDA and Metal validation

[Build and run](../runtime/kernels/README.md) · [CUDA stream log](validation/rtx4090.jsonl) · [Metal stream log](validation/m4-pro.jsonl)

## Checkpoint compatibility

The resident test loads Folio-Mixed with strict parameter names. The original 64 PG19 backgrounds supply 1,024 held-out passages of 64 tokens each at 8k. Every predicted token must match for a passage to count. Each step uses the gold prefix. The GPU runs used the same weights, token IDs and sample seeds as the published test.

| Backend | Exact passages | Correct tokens |
|---|---:|---:|
| Ascend 910B3, paper Table 2 | 1,001 / 1,024 | [65,499 / 65,536](../paper/data/52_copy64.csv) |
| RTX 4090, native CUDA | 1,002 / 1,024 | 65,498 / 65,536 |
| M4 Pro, native Metal | 1,003 / 1,024 | 65,500 / 65,536 |

The BF16 implementations differ in reduction order and can choose different candidates. The table measures port consistency. All three rows use the same model.

A separate disk check takes the last passage in the first background. The model ingests the prefix in tiles, then feeds each greedy prediction back for 64 steps. Both ports reproduced the 64 targets and the resident run's 64 first-ranked upper-block anchors for this one passage. Run `python3 -m kernels.check_stream "$device" --direct --generate` inside runtime after setup. Without `--generate`, the same check uses gold prefixes.

## Native kernels and gradient updates

The [kernel checks](../runtime/kernels/check.py) compare both outputs and gradients with PyTorch under repeated and masked indices. Maximum absolute error across the two devices was below 1.5e-6 for attention and 1.0e-5 for candidate matching. Independent FIFO tests cover the 66-token delay and both retention capacities.

The initial port (5b132f3) completed one 8,192-token AdamW update on each backend with Folio-Mixed, scoring 512 shifted targets. The update checked finite gradient norm, nonzero gradients on both address projections, write gates and reader weights, and a change in the lower Ledger projection. CUDA peak allocated memory fell from 3,305 to 2,809 MiB when the native candidate matcher replaced explicit gathers with the same reader. The training loss was 4.9478 in both CUDA runs and 4.9482 on MPS.

## Resident training throughput

The [benchmark](../runtime/kernels/README.md#resident-training) runs a complete AdamW update per 8,192-token input on Folio-Mixed. Language modeling supervises 8,191 next-token predictions. Copy supervises 16 passages of 64 tokens each. Rates count **input tokens per second**. The comparison is against the previous resident port on the same device. The paper's million-token Ascend replay experiment has a separate protocol.

| Device | Task | Original | Optimized eager | Optimized CUDA Graph | Best / original |
|---|---|---:|---:|---:|---:|
| RTX 4090 | Language modeling | 43,639 | 78,035 | 157,894 | 3.62× |
| RTX 4090 | Copy | 44,112 | 78,287 | 182,778 | 4.14× |
| M4 Pro | Language modeling | 4,530 | 10,602 | — | 2.34× |
| M4 Pro | Copy | 4,855 | 12,310 | — | 2.54× |

Each process starts at the same published weights and uses successive PG19 train00 rows, with fixed per-row seeds for copy. Timing includes layout construction, routing, forward, loss over all 32,000 classes, backward, clipping to norm 1, AdamW with learning rate 1e-5 and betas (0.9, 0.95), and device synchronization. Inputs are staged on device before timing. Four untimed updates include graph capture where applicable. The [RTX 4090 log](validation/train-rtx4090.jsonl) records 20 timed updates per row and the [M4 Pro log](validation/train-m4-pro.jsonl) records eight. Loss and norm arrays include warmup. A separate 100-step RTX 4090 run sustained 158,214 input tokens/s on language modeling.

CUDA Graph trades memory for fewer CPU launches. Peak allocator reservations for language modeling were 6,362 MiB originally, 3,900 MiB with optimized eager execution and 6,780 MiB with graph replay. Copy reserved 3,852, 2,942 and 5,542 MiB respectively. These figures include warmup, cached blocks and graph pools.

Mean language loss over timed steps changed from 5.47896 to 5.47882 on CUDA and from 5.53434 to 5.53468 on MPS. With frozen weights and training geometry, CUDA scored 1,002 exact passages and 65,499 correct tokens on the held-out panel above. MPS scored 1,002 and 65,500. The [training checks](../runtime/kernels/check_training.py) compare state and loss gradients with PyTorch. The CUDA check also compares each replayed loss with a fresh forward pass at the same weights, changes the query count, forces a wider live set with 8,192 distinct IDs and verifies that all eight updates advance AdamW.

## SSD stream

The [benchmark](../runtime/kernels/bench.py) loads Folio-Joint and checks the SHA-256 digest of the 1,048,577-token input. The stream grows without resetting state. At each endpoint the final 256 tokens are fed individually with the real prefix. Each prediction returns to the host. The rates below measure that interval. The prefill rate covers the preceding increment. Index and KV figures count mean requested read bytes per decoded token, including index maintenance. Free generation and end-to-end prompt latency have separate protocols.

| Backend | Endpoint | Prefill tokens/s | Decode tokens/s | Index KiB | KV KiB | Tensor memory MiB |
|---|---:|---:|---:|---:|---:|---:|
| RTX 4090 | 8k | 3,444 | 50.18 | 11.58 | 10.38 | 250.22 peak |
| RTX 4090 | 1M | 4,122 | 49.88 | 47.97 | 32.00 | 293.17 peak |
| M4 Pro | 8k | 1,092 | 10.06 | 11.45 | 10.25 | 363.38 live |
| M4 Pro | 32k | 608 | 10.40 | 18.92 | 21.91 | 389.40 live |

CUDA reports PyTorch peak tensor allocation across prefill and decoding for each interval. MPS reports live tensor allocation at the end of the interval on unified memory. These counters exclude the external files and host I/O buffers. The logs are single functional runs on different hosts with other validation work in progress. Use an idle machine for controlled throughput measurements.

- NVIDIA GeForce RTX 4090, Linux x86-64, PyTorch 2.3.0+cu121, CUDA toolkit 12.1, XFS, O_DIRECT and Linux AIO. The run reached 1,048,576 tokens.
- Apple M4 Pro, macOS 27.2, PyTorch 2.8.0, Metal, F_NOCACHE and POSIX I/O. The run stopped at 32,768 tokens.

The [Ascend reproduction guide](reproduce.md) points to the original aligned-scan SSD engine. Its eight archived timing intervals match the original run log. During this port the Linux host libraries and 4/8-bit codecs were built and checked separately. The reorganized CANN device build still needs an Ascend hardware rerun. The paper and its archived measurements remain unchanged.
