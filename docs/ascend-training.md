# Training Folio on Ascend 910B3

## 8k training with queued layers

On Ascend 910B3, Folio reaches **126,216 input tokens/s on one card** and **242,290 on two cards**. The `tiled` path accelerates the two-block 8k model and the 12-layer full-attention control. The 32k–1M host-replay path still uses `deep`.

[Per-step timings, gradients and pilots](validation/train-910b3-tiled.jsonl) · [Layer submission](../runtime/kernels/ascend/train/block_queue.cpp) · [First sparse reader](../runtime/kernels/ascend/train/matrix_reader.cpp)

### Matched crossover

| Model | Path | Card 0 tok/s | Card 1 tok/s | Pooled tok/s per card | Forward ms | Backward ms | Clip + update ms | Wall ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Folio | deep | 102,339 | 102,327 | 102,333 | 42.77 | 34.83 | 2.03 | 80.05 | 1,826 |
| Folio | tiled | 125,652 | 126,785 | **126,216** | 32.52 | 30.15 | 1.93 | 64.90 | 1,826 |
| Full12 | deep | 156,033 | 160,678 | 158,321 | 22.68 | 26.73 | 1.80 | 51.74 | 1,522 |
| Full12 | tiled | 183,983 | 185,918 | **184,946** | 16.57 | 25.68 | 1.81 | 44.29 | 1,552 |

Each card ran all four arms, in opposite orders. Each arm restored its released mixed checkpoint and took four warmups followed by 64 updates on PG19 train00 rows 4–67. Each update covers 8,192 input tokens and 8,191 labels, gradient clearing, input transfer, forward, backward, clipping, fused AdamW at 1e-5 and device synchronization. Disk input and checkpoint writes are outside the timer. Pooled rates use combined tokens divided by combined elapsed time. Peak is the larger maximum allocated tensor memory on the two cards. Event intervals exclude part of the host work.

Folio gains 23.3% in throughput. Applying the common layer optimization to Full12 gives it a 16.8% gain. The remaining 20.61 ms gap is concentrated in forward (15.95 ms). At this length Folio reaches 68.2% of Full12 throughput.

### What runs on the device

- The host queues normalization, projections, Split Horizon packing, fused attention, residual updates and SwiGLU in one command per ordinary layer per direction. CANN executes multiple kernels within each command. The sparse reader uses separate input and output commands around its own attention. Both model families keep FP32 trainable weights and BF16 dense activations.
- Ledger computes expiry once per row. An Ascend C pass writes the shared Boolean mask directly. The attention scheduler skips future tiles, retaining a 512-column forward margin for numerical stability and zero extra columns in backward. The exact mask still excludes every future key. This 8k path allocates a 64 MiB mask and processes expired entries inside scheduled tiles. The long replay implementation separately compacts live keys by query tile.
- The lower reader packs contiguous 64-query tiles and their left neighbors for batched matrix products. A vector kernel scores four remote pages per query. Local and remote logits share one softmax. Separating confidence multiplication from bias addition preserves the rounding used by the second block's address selection. The upper reader uses the existing vector operation. Both keep the fused sparse backward.

Separate event probes cover eight steps after four warmups. These intervals include dispatch gaps and instrumentation. The deep probe ran on card 1 and the tiled probe on card 0. Parent intervals include their children.

| Folio forward across both blocks | deep ms | tiled ms |
|---|---:|---:|
| Feature construction including token state | 11.86 | 11.91 |
| Two Ledger layers | 5.13 | 3.26 |
| Address alignment | 3.33 | 2.63 |
| Candidate encoding, matching and ranking | 6.14 | 6.20 |
| Six sliding-window layers | 9.29 | 3.63 |
| Lower sparse read | 3.84 | 2.17 |
| Upper sparse read | 2.78 | 2.76 |

The two reader backward calls take another 6.40 ms in the tiled probe. The feature path, address matching and the sparse adjoint account for much of the remaining work.

### Two-card and numerical checks

Each rank processed a separate PG19 row. After four warmups each run measured 96 synchronous updates, including gradient averaging, clipping and AdamW. Both ranks finished with identical packed parameters. Combined throughput divides 96 × 16,384 by the longer rank time.

| Model | Combined tok/s | Scale vs one card | Sync + clip ms per rank | Peak MiB per card |
|---|---:|---:|---:|---:|
| Folio | 242,290 | 1.92× | 4.43 / 4.47 | 1,681 |
| Full12 | 347,499 | 1.88× | 3.93 / 3.86 | 1,384 |

At identical weights, all 5,635,752 compared Folio slots matched the original reference, including empty slots. Each case compares four slots for 8,192 lower and 8,191 upper queries. The two exploration panels reuse the first eight PG19 rows. Six stress inputs cover constant, periodic, unique and random IDs.

| Comparison to reference | Cases | Max absolute loss difference | Min gradient cosine | Max relative gradient error |
|---|---:|---:|---:|---:|
| Folio, ordinary | 64 | 2.63e-5 | 0.9999958 | 0.285% |
| Folio, exploration 1 | 8 | 1.24e-5 | 0.9999962 | 0.272% |
| Folio, exploration 2 | 8 | 2.34e-5 | 0.9999964 | 0.268% |
| Folio, stress | 6 | 1.63e-5 | 0.9999991 | 0.135% |
| Full12 | 32 | 9.54e-7 | 0.9999938 | 0.356% |

Both checkpointed language trainers completed a separate four-step pilot from random initialization, evaluated 32 development rows and saved a resume checkpoint. The Folio pilot exercised exploration levels 2, 1, 0, 0.

### Reproduction

Use the runtime environment and data described below. Rebuild the training library and its native queue together. Launch the two crossover jobs concurrently. Run other commands separately.

```bash
cd runtime
source env.sh
bash kernels/ascend/train/build.sh
taskset -c 40-55 python -m kernels.ascend.train.bench 0 layers forward 64 &
pid=$!
taskset -c 56-71 python -m kernels.ascend.train.bench 1 layers reverse 64
wait "$pid"
python -m kernels.ascend.train.verify 0 folio tiled 64
python -m kernels.ascend.train.verify 0 folio tiled 8 1
python -m kernels.ascend.train.verify 0 folio tiled 8 2
python -m kernels.ascend.train.verify 0 folio tiled 6 0 stress
python -m kernels.ascend.train.verify 1 full tiled 32
python -m kernels.ascend.train.parts 0 tiled
python -m kernels.ascend.train.parts 1 deep
for arm in folio full; do
    taskset -c 40-71 torchrun --standalone --nproc-per-node=2 --module kernels.ascend.train.parallel "$arm" tiled 96
done
```

The CPU ranges match the test node. Adjust them for the allocated cores. The language trainer records the source digest. Resume earlier checkpoints with their original source revision and training mode.

## Earlier benchmarks with the deep path

The prior `deep` training path reaches **103,717–108,037 input tokens/s per card at 8k** across two crossovers and **40,358 at 1M**. It keeps both Folio blocks, the same Split Horizon scoring, the full vocabulary and the original candidate schedule. The 8k comparison uses the preceding optimized trainer as the baseline. The long-context comparison uses the paper's host-replay path. All four configurations in the 8k crossover use the same fast vocabulary loss and gradient clipping.

[Per-step records](validation/train-910b3-deep.jsonl) · [First optimization round](ascend-training-initial.md) · [Paper setup and data](reproduce.md) · [Ascend C and Python](../runtime/kernels/ascend/train)

### Single-device training

Both boards ran all four configurations, one in forward order and one in reverse. The pooled rate divides all timed tokens by the sum of both boards' elapsed times. It represents one card. A separate experiment below measures simultaneous two-card updates.

### 8k resident training

| Model | Path | Card 0 tok/s | Card 1 tok/s | Pooled tok/s | Forward ms | Backward ms | Clip + update ms | Wall ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Folio | Previous | 62,953 | 60,696 | 61,804 | 61.43 | 68.83 | 1.80 | 132.55 | 2,128 |
| Folio | New | 107,718 | 108,359 | **108,037** | 40.48 | 33.08 | 1.85 | 75.83 | 1,826 |
| Full12 | Previous | 111,352 | 111,974 | 111,662 | 33.75 | 37.27 | 1.74 | 73.36 | 1,444 |
| Full12 | New | 150,648 | 163,830 | **156,963** | 23.67 | 26.28 | 1.74 | 52.19 | 1,522 |

The new path saves 56.72 ms per Folio update, including 35.75 ms in backward. Training starts from each model's released mixed checkpoint. Each run takes four warmup steps, then 64 timed steps on PG19 train00 rows 4–67, one row per update. Each row has 8,192 input tokens and 8,191 next-token targets. Timings cover input transfer, gradient clearing, forward, backward, clipping at unit norm, fused AdamW at 1e-5 and step synchronization. Data loading, checkpoint I/O and profiler hooks are outside these timings. Phase boundaries use NPU events. Forward includes the vocabulary loss and its internal gradient calculation. Peak is the larger of the two boards' maximum allocated tensor memory.

### Early address exploration

The curriculum expands the number of candidate slots per token in both blocks. The previous 8k implementation fell back to gathering each candidate's features when exploration was active. The new path computes similarities in 64-slot tiles and ranks the complete list once. Padding is removed before ranking and confidence normalization.

| Training steps | Slots | Previous tok/s | New tok/s | Speedup | Previous → new peak MiB |
|---|---:|---:|---:|---:|---:|
| 1–500 | 160 | 9,467 | 81,679 | **8.63×** | 6,243 → 1,984 |
| 501–1,250 | 112 | 12,802 | 86,965 | **6.79×** | 4,854 → 1,958 |
| 1,251 onward | 64 | 61,804 | 108,037 | **1.75×** | 2,128 → 1,826 |

The two expanded budgets use independent 4 + 16 step crossovers at fixed exploration settings and the same starting weights. The last row repeats the resident result. These rates measure individual phases.

### Sustained training from initialization

Each model trained for 2,048 updates from seed 3501, reading all 16,777,216 input tokens of the first PG19 shard in order. Both processes saved a checkpoint at 1,024, exited, restarted and restored optimizer and RNG state. The input digests agree at every logged step. This run uses the standard 40,960-step learning-rate schedule with the optional pause argument.

| Model | Step 100 dev PPL | 500 | 1,024 | 1,250 | 2,048 | Training seconds | Input tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Folio | 4,430.04 | 317.89 | 177.68 | 146.36 | 110.81 | 185.308 | 90,537 |
| Full12 | 4,030.72 | 307.46 | 199.01 | 168.61 | 126.51 | 104.630 | 160,348 |

Folio averaged 79,337, 85,475 and 105,782 tokens/s in the three successive phases. These rates include cold steps and exclude validation, startup and checkpoint I/O. The trainer synchronizes at logging boundaries. Folio used card 0 and Full12 card 1. Perplexities are early observations on the same 32 validation rows, 5% into a single-seed run. Validation uses the standard logits path and has a separate memory cost. The recorded process peaks reached 4,055 MiB and 2,395 MiB during the first half.

## Long contexts

Folio processes 32,768-token chunks and replays earlier chunks from host memory during backward. Full12 uses the vendor's fused causal attention and gradient with 8,192-query tiles. The new path accelerates both models. Switching to the replay engine changes the cost per token, so the 8k resident measurement belongs in a separate table.

| Input | Folio previous tok/s | Folio new tok/s | Gain | Full12 previous tok/s | Full12 new tok/s | New Folio / new Full12 | New peak MiB Folio / Full12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32k | 45,647 | 56,720 | 24.3% | 66,151 | 78,891 | 0.72× | 3,856 / 4,184 |
| 64k | 44,105 | 59,820 | 35.6% | 40,155 | 44,117 | 1.36× | 4,682 / 7,774 |
| 128k | 42,866 | 55,713 | 30.0% | 21,900 | 22,948 | 2.43× | 5,471 / 14,992 |
| 256k | 39,876 | 50,186 | 25.9% | — | — | — | 6,310 / — |
| 512k | 38,552 | 46,051 | 19.5% | — | — | — | 7,619 / — |
| 768k | 36,257 | 43,106 | 18.9% | — | — | — | 8,257 / — |
| 1M | 31,726 | 40,358 | 27.2% | — | — | — | 8,944 / — |

The first measured length where Folio leads is 64k. At 32k through 128k each card ran one warmup and five measured updates per arm and length. At 256k and above, card 0 ran both Folio paths with one warmup and three measured updates per configuration. The order alternated by length, beginning with the reference at 256k. A separate source build ran on a disjoint set of CPU cores during the 256k–768k sweep. At 1,048,576 tokens the new path took 26.31, 25.90 and 25.73 seconds. The peak increased from 8,914.6 to 8,943.7 MiB. The separate host history reached 8,535.9 MiB in both runs. Host history counts the replay engine's allocations only. Process RSS and allocator statistics describe different memory pools.

Inputs are contiguous slices from the released train.bin beginning at row 1,024 and advancing by 128 rows per update. Each record includes a digest of the int64 input. The same length and step have matching digests across all measured configurations. The step includes transfer, loss on all next-token targets, backward, unit clipping and AdamW with learning rate 5e-6 times the one-based step number. The 1M run measures training with RAM replay. SSD generation uses a separate engine. The [paper comparison](reproduce.md) retains the original 1M Full12 result.

## What changed

- **QKV and Split Horizon.** One vector kernel normalizes projected queries and keys, rotates the positional channels and writes the attention layout. Its adjoint merges overlapping window gradients. The resident Ledger layers share one visibility mask and store a single key/value sequence per layer instead of repeating it across query tiles. Full12 uses the same packing code.
- **Per-token state.** Two passes perform six local and seven strided scan stages. A 64-row halo preserves segment boundaries. The reverse scan reads in reverse order directly. The inverse permutation replaces a general scatter-add when each row occurs once.
- **Addressing and sparse reading.** The first block retains the reference ordering of gate arithmetic and reader reductions, since its output affects the second block's discrete choices. Both readers share a fused backward over 65 local and up to 16 remote rows. The second reader also uses the fused forward. The encoder uses the reference straight-through gradient at quantization. Hash lookup and discrete page IDs receive no gradient. The loss still trains the address features through continuous confidence scores and the reader.
- **Long replay.** The new path reuses packed projections and the sparse history gradient kernel, merges adjacent local gradients directly, parallelizes the gate reduction and evaluates the vocabulary in 2,048-row tiles. The replay scheduler caches the two operation sequences separately.

## Why 8k still favors full attention

The 64 timed PG19 rows average 1,933 distinct token types and 9,695,504 legal query-key pairs per Ledger layer. Count a row through its replacement query or its 64th successor, whichever comes later, clamped to the sequence end. Six local layers add 530,400 pairs each. With two readers capped at 81 positions per query, Folio has at most 23.90 million pairs on average. Full12 has 402.70 million. Both counts omit the head dimension.

This **16.85×** ratio applies to visible pairs. The two Ledger layers each submit an 8,192 × 8,192 masked domain. Sliding layers submit 512 × 576 tiles. Their shapes cover 6.92× and 8.90× the legal pairs respectively. The device may skip subtiles. These ratios describe submitted shapes, not measured FLOPs.

The vocabulary alone costs about 403 GFLOPs per update for either model. QKV, output and feed-forward projections add roughly 395 GFLOPs for Folio and 416 for Full12. The dense sublayers use widths of 704 in ten Folio layers and 576 in twelve Full12 layers. Counting a multiply-add as two FLOPs, the ideal training work for QK and AV is approximately 12 × width × legal pairs, or at most 73.4 GFLOPs for Folio versus 1,237 for Full12. These products give a ratio near **2.36×** before accounting for masks, state scans, routing, memory traffic, kernel launches and replay.

### Measured operator costs

In a separate 16-step NPU-event probe, the Ledger and window attention calls together saved 15.68 ms relative to Full12's causal attention. Address operations and sparse reads alone took 21.23 ms. The additional state work, projections, pointwise operators and dispatch overhead also affect elapsed time.

| Selected forward + backward intervals | Folio ms | Full12 ms |
|---|---:|---:|
| Fused attention calls | 8.83 Ledger + 5.50 window | 30.01 causal |
| Address encoding, similarity and ranking | 8.92 | — |
| Sparse reader pair | 12.31 | — |
| Affine state scans | 2.53 | — |
| Packed QKV normalization, position and layout | 3.83 | 4.66 |
| Vocabulary loss including logits and gradients | 3.59 | 3.84 |
| All other work and instrumentation | 48.92 | 22.50 |
| Instrumented step | 94.42 | 61.01 |

Folio ran on card 0 and Full12 on card 1. Events bracket selected operations and the corresponding autograd nodes. The attention entries exclude the linear projections. The unclassified interval includes the FFNs, matrix projections, alignment, feature construction, optimizer and gaps between events. Hooks raise total time relative to the uninstrumented crossover. A separate set of nested forward probes (`profile` in the log) has overlapping intervals.

The CANN kernel-details exports contain 2,841 entries for previous Folio, 1,434 for new Folio and 711 for new Full12. The RMSNorm entries fell from 47 to 27 for Folio. The previous trace included 30 IndexAdd tasks and 69 related casts. These entries disappear from the new trace. CANN omits some custom and fused work from this export, so only use it to inspect named tasks. Elapsed times and idle fractions cannot be reconstructed by summing these entries.

## Synchronous data parallelism

Two 910B3s connected by HCCS process different PG19 rows. Each rank contributes 8,192 tokens per update. The benchmark averages one packed FP32 gradient buffer, broadcasts the clipping norm, clips and runs AdamW. It checks the first reduction against an independent concatenation of gradients and verifies bitwise equality of both final parameter buffers. The two-card rates include communication.

| Path | Combined tok/s | Scale vs one card | Synchronize + clip ms, ranks 0 / 1 | Peak MiB per card |
|---|---:|---:|---:|---:|
| Folio previous | 117,344 | 1.90× | 10.71 / 4.33 | 2,048 |
| Folio new | **190,192** | **1.76×** | 11.54 / 4.39 | 1,746 |
| Full12 new | 300,361 | 1.91× | 6.03 / 4.01 | 1,426 |

After four warmups, throughput uses 96 × 16,384 input tokens divided by the longer sum of rank times. The synchronization interval includes waiting for the slower rank. Folio's gradient buffer is 66,301,592 bytes. The new Folio run spends 74.60 and 81.74 ms outside synchronization and clipping on ranks 0 and 1. Both processes were restricted to the allocated host cores, 40–55 and 56–71. This benchmark measures synchronous updates. The checkpointed language trainer runs on one device per model.

## Numerical checks

The checks compare at **identical weights** before updating. They cover full gradients and selected slots from both Folio blocks, including empty slots. The 8k comparison counts four slots for all 8,192 lower queries and four for the first 8,191 upper queries. The streamed path records both blocks at every position. All **15,335,080** Folio slot values in this panel agreed with the reference. The gradient and loss differences below reflect finite-precision changes in the reduction order.

| Check | Inputs | Max absolute loss difference | Min gradient cosine | Max relative gradient error |
|---|---:|---:|---:|---:|
| Folio 8k, ordinary | 64 | 2.63e-5 | 0.9999959 | 0.284% |
| Folio 8k, expanded slots | 8 + 8 | 2.34e-5 | 0.9999961 | 0.276% |
| Folio 8k, stress | 6 | 1.63e-5 | 0.9999991 | 0.127% |
| Full12 8k | 32 | 9.54e-7 | 0.9999936 | 0.363% |
| Folio 32k / 64k | 1 + 2 | 1.20e-6 | 0.9999987 | 0.164% |
| Full12 32k / 64k | 1 + 2 | 9.54e-7 | 0.9999982 | 0.184% |
| Folio 1M | 1 | 7.46e-8 | 0.9999999 | 0.016% |

Stress rows include constant, periodic (4, 65 and 127), unique and seeded random tokens. The tests use the published model dimensions and complete next-token labels. The reported differences describe these inputs. Different gradient reductions can change later training trajectories.

## Independent build check

A separate source tree was populated from the runtime sources with only the data and model directories linked to the test data. The full default Ascend build produced 25 shared libraries after fixing the decode module's relative include. Training used the new tree's import paths. Both models passed 8k and 64k same-weight checks. These repeated checks are separate from the panel above.

The isolated build repeated the 4 + 64 step crossover on each card. Folio improved from **62,003 to 103,717 tok/s** (1.67×). Full12 improved from 108,760 to 159,478 tok/s (1.47×). These are independent repetitions of the 8k comparison. The first crossover's 108,037 tok/s and the rebuilt crossover's 103,717 cover a 4% spread. All sustained, parallel and long-sweep measurements above use the first installation.

## Reproduce

Use the [environment instructions](reproduce.md) to load CANN and run `python3 fetch.py all` from the root. These measurements used CANN 8.0.RC2, PyTorch 2.1.0 and torch_npu 2.1.0.post3. For the first installation the test host rebuilt the training library and reused the existing compatible attention, matching, queue and replay libraries. A fresh clone needs the complete build. Run commands below inside `runtime`.

```bash
source env.sh
bash build.sh ascend

# Crossover. Use the same two commands with "explore" and 16 steps for early training.
python -m kernels.ascend.train.bench 0 crossover forward 64 &
first=$!
python -m kernels.ascend.train.bench 1 crossover reverse 64
wait "$first"

# Separate diagnostic jobs
python -m kernels.ascend.train.parts 0 deep
python -m kernels.ascend.train.budget 0 folio
python -m kernels.ascend.train.budget 1 full
python -m kernels.ascend.train.bench 0 folio deep 16 /tmp/folio-trace-new

# Two-card synchronized benchmark
torchrun --standalone --nproc-per-node=2 --module kernels.ascend.train.parallel folio deep 96

# Same-weight checks
python -m kernels.ascend.train.verify 0 folio deep 64
python -m kernels.ascend.train.verify 0 folio deep 8 1
python -m kernels.ascend.train.verify 0 folio deep 8 2
python -m kernels.ascend.train.verify 0 folio deep 6 0 stress
python -m kernels.ascend.train.verify 1 full deep 32
python -m kernels.ascend.train.stream 0 folio check 64 2
python -m kernels.ascend.train.stream 0 folio check 1024 1

# Long-context updates. Length is in units of 1024. Discard step zero.
python -m kernels.ascend.train.stream 0 folio deep 64 6
python -m kernels.ascend.train.stream 0 full deep 64 6
python -m kernels.ascend.train.stream 0 folio deep 1024 4
```

Use `fast` for the previous 8k and parallel benchmarks and `base` for the previous long path. The long driver accepts 32, 64, 128, 256, 512, 768 and 1024 for Folio and up to 128 for Full12. At longer lengths the original Full12 benchmark uses a separate replay strategy. The 8k driver expects a single contiguous int64 sequence, four heads of width 64 and the 32,000-class vocabulary. It computes all 8,191 predictions.

### Language training

Set `FOLIO_FAST_TRAIN=3` for `tiled`, `2` for `deep` or `1` for `fast`. Leave it unset for the original training path. Start in a fresh directory. The optional final argument pauses after a regular checkpoint at a multiple of 1,024. The schedule still spans 40,960 updates. Omit the final argument to train to completion. Resume from the same source revision with the same mode. The trainer checks the source digest.

```bash
export FOLIO_FAST_TRAIN=3
python block60/lm60.py 0 u4 pilot-tiled pilot
python block60/lm60.py 0 u4 sustained fresh 1024
python block60/lm60.py 0 u4 sustained resume 2048
```

Use `full12` in place of `u4` for the matched full-attention control. The two models write separate subdirectories.
