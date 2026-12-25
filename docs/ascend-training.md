# Training Folio on Ascend 910B3

## Folio and fused full attention from 8k to 1M

At 1M, Folio averages 8.76 seconds per training step and Full12 averages 393.26 seconds. The resulting 44.87× ratio compares end-to-end training on a single 910B3.

| Context | Folio tokens/s | Full attention tokens/s | Folio / Full |
|---|---:|---:|---:|
| 8k | 187,818 | 184,408 | 1.02× |
| 32k | 182,639 | 79,292 | 2.30× |
| 64k | 145,754 | 44,594 | 3.27× |
| 128k | 137,826 | 23,371 | 5.90× |
| 256k | 134,926 | 11,121 | 12.13× |
| 512k | 129,723 | 5,420 | 23.94× |
| 768k | 125,373 | 3,629 | 34.55× |
| 1M | 119,635 | 2,666 | 44.87× |

[Recompute the table](validation/training_curve.py) with `python3 docs/validation/training_curve.py` from the repository root. Add `--plot` with Matplotlib installed to regenerate the figure. Each rate divides total input tokens by total elapsed time, including the forward pass, loss, backward pass, gradient clipping, AdamW and device synchronization.

- **8k.** The [resident runs](validation/train-910b3-reader.jsonl) pool two independent devices per model, each with 384 timed PG19 updates after four warmups. The separate synchronous two-device benchmark reports aggregate throughput.
- **32k through 1M.** Each length starts from the released mixed checkpoints. The [new Folio sweep](validation/train-910b3-curve.jsonl) matches the device ordinal and all four input hashes of the recorded Full12 run, including the warmup. Each model trains on three timed sequences after warmup. The sequences begin at rows 1,152, 1,280 and 1,408 of `train.bin`. Each step supervises every next-token target and makes one optimizer update. The runs were recorded separately on Ascend 910B3.
- **Full12.** All 12 layers use [CANN fused causal attention and its gradient](../runtime/block74/flash74.py). At 32k–128k, the [optimized dense path](validation/train-910b3-deep.jsonl) also fuses projections and uses the tiled loss. At 256k–1M, the [paper measurements](../paper/data/74_steps.csv) use 8,192-query tiles. At 512k and above, [Full12 replays the surrounding layer operations](../runtime/block74/full74.py) while retaining attention outputs and softmax statistics for backward.
- **Folio.** The direct path has an 11 GiB device history budget. The [longer two-board endpoint study](#cross-tile-state-and-history-layout) pools 80 timed steps at 32k and 16 at 1M. Its rates use more inputs than the three-step matched comparison here.

To repeat the long-sequence comparison, follow the [environment setup](reproduce.md#environment) and run from `runtime`. The two device ordinals match the archived baseline. Omit step 0 from each group.

```bash
for k in 32 64 128 256 512 768; do
    python -m kernels.ascend.train.stream 0 folio direct "$k" 4 11264
done
python -m kernels.ascend.train.stream 1 folio direct 1024 4 11264
for k in 32 64 128; do
    python -m kernels.ascend.train.stream 0 full deep "$k" 4
done
python block74/full74.py 0 256 512 768
python block74/full74.py 1 1024
```

## 8k training with matrix-based sparse readers

At the standard 64-candidate budget per query per block, two-block Folio and fused Full12 reach similar training throughput on Ascend 910B3. In the first crossover Folio ran at **189,745 input tokens/s**, up **39.3%** from the previous Folio implementation. Full12 reached **185,658 tokens/s**. The first 1,250 steps from scratch use wider candidate lists. We report those phases separately below.

[Measurements](validation/train-910b3-reader.jsonl) · [Reader forward](../runtime/kernels/ascend/train/matrix_reader.cpp) · [Reader backward](../runtime/kernels/ascend/train/matrix_grad.cpp) · [Native submission](../runtime/kernels/ascend/train/block_queue.cpp) · [Counter probe](../runtime/kernels/ascend/train/probe_reader.py)

### Full training steps

Each of two boards ran all three implementations in separate processes. Card 0 ran the previous Folio, Full12 and the new Folio in that order. Card 1 ran Full12, the new Folio and the previous Folio. Each process restored its released mixed checkpoint, warmed up on four PG19 rows and measured 192 updates on rows 4–195 of `train00.bin`. Folio has 16,575,398 parameters and Full12 has 16,654,080. Both use one sequence of 8,192 tokens, a 32k vocabulary, all 8,191 next-token labels and the same tiled loss. Full12 uses CANN fused causal attention and its fused gradient in all 12 layers.

Wall time includes transfer, clearing gradients, forward, backward, clipping, fused AdamW at 1e-5 and synchronization after each step. Device events measure the middle three intervals. Pooled single-card throughput divides total tokens by the sum of the two run times. Peak is the higher maximum tensor allocation after warmup.

| Model | Card 0 tok/s | Card 1 tok/s | Pooled tok/s | Forward ms | Backward ms | Clip + update ms | Wall ms | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Folio (2d218b1) | 135,370 | 137,127 | 136,243 | 29.63 | 28.20 | 1.95 | 60.13 | 1,744 |
| Folio (matrix readers) | 192,160 | 187,390 | **189,745** | 20.45 | 20.57 | 1.85 | 43.17 | 1,859 |
| Full12 | 186,166 | 185,153 | 185,658 | 16.48 | 25.63 | 1.76 | 44.12 | 1,447 |

Folio saved 16.95 ms per step over the previous revision at a cost of 115 MiB of peak allocation. Compared with Full12, Folio spent 3.97 ms more on forward and 5.06 ms less on backward. The small net difference is sensitive to placement and run variation.

The final code (6b594c3) repeated the crossover with 384 measured steps per arm per card. Card 0 started with Full12 and card 1 started with Folio. Folio reached **187,818** and Full12 **184,408** tokens/s per card (+1.85% for Folio). The pooled 95th-percentile step time was 45.07 ms for Folio and 45.19 ms for Full12.

On two 910B3s the final build processed **358,432 tokens/s** for Folio and **344,821** for Full12 with synchronous data parallelism. Folio reaches 1.91× its single-card rate. Each rank processes a different row and gradients are averaged before clipping. Synchronization and clipping averaged 3.91 and 4.01 ms on the two Folio ranks, compared with 4.08 and 4.04 ms for Full12. Rates use the longer elapsed time across ranks over 192 measured steps. Packed parameters agreed across ranks at the end of each run. The earlier two-card Folio run (`sync4`) reached 358,118 tokens/s.

### Work on the matrix engine

Each reader groups 64 queries with a 64-row left halo and the current tile. The per-query mask retains positions from `t-64` through `t`, clipped at zero. It excludes those same positions from the four remote pages. The two 32-channel parts of each Split Horizon dot product share a batched matrix call. After applying the distance coefficient, the 128 local columns and 16 page columns share a single FP32 softmax. A second matrix call applies the local values. The remote page lists vary by query and use indexed vector operations.

Backward reuses the FP32 probabilities and unrounded output. The softmax derivative includes the separate gradient from the direct value head. Four matrix products compute local gradients for probabilities, values, queries and keys. A source tile receives contributions from its own group and the next group's halo. The kernel folds these together, adds FP32 gradients scattered from remote pages and rounds once to BF16. Both readers now follow this path. Each submits a single native operation per direction that enqueues multiple kernels on the current stream.

The probe captures activations and both output gradients from the same PG19 example (zero-based row 2). Each block runs six warmups and 64 timed repetitions. Times are medians of device events. Profiling runs separately for three repetitions with CANN PipeUtilization. The average numbers of selected pages per query were 1.19 and 2.37.

| Revision and block | Forward ms | Backward ms | Batched matrix calls | MAC time µs | Cube utilization inside matrix calls |
|---|---:|---:|---:|---:|---:|
| 2d218b1 lower | 1.946 | 2.979 | 2 | 17.52 | 92.68% |
| 2d218b1 upper | 2.457 | 3.169 | 0 | 0 | — |
| New lower | 0.801 | 0.804 | 6 | 54.33 | 85.25% |
| New upper | 0.831 | 0.847 | 6 | 54.28 | 89.52% |

The sum of the four reader intervals fell from **10.55 to 3.28 ms** (3.21×). The sum of CANN `aic_mac_time(us)` over BatchMatMulV2 calls grew from 17.52 to 108.62 µs. More of the reader runs on matrix units. Within the matrix calls themselves, duration-weighted `cube_utilization(%)` fell slightly. These counters describe the profiled matrix kernels only.

The first probe ran the new code on card 0 and the previous code on card 1. Reversing the cards gave 10.54 ms for the previous reader and 3.37 ms for the new reader (3.13×).

The isolated reader accounts for part of the end-to-end change. Other changes group the token-state scans and their gradients, write statistics, alignment, projections and residual injection. Two levels of bitmaps skip empty groups of addresses while keeping the original candidate ordinals. The gate projection pads its three input features with zeros to align loads and retains the three-way softmax. During exploration, the confidence gradient uses one normalizer over all 112 or 160 slots, including a partial final vector tile. The 8k path still materializes the resident Ledger mask. Long-sequence host replay and SSD decoding use separate implementations.

### From scratch on the first PG19 shard

Both arms started from random initialization (seed 3501) and followed the first 2,048 updates of the 40,960-step schedule. Each saw 16,777,216 input tokens. The rolling token digests agreed at each logged step. We swapped cards for a second run with the same seed. The table pools elapsed training time across the two placements. Timing includes the first update and synchronizes at logging intervals. Validation and checkpoint I/O are timed separately.

| Updates | Folio candidates | Folio tok/s | Full12 tok/s | Folio vs Full12 |
|---|---:|---:|---:|---:|
| 1–500 | 160 | 146,655 | 171,259 | -14.37% |
| 501–1,250 | 112 | 164,527 | 186,227 | -11.65% |
| 1,251–2,048 | 64 | 195,115 | 186,264 | +4.75% |
| 1–2,048 | All | 169,849 | 182,350 | -6.86% |

Training averaged **98.78 s for Folio and 92.01 s for Full12**. Wider exploration cost 8.36 s more than Full12. The following 798 steps recovered 1.59 s. The highest tensor allocations over the training process, including exploration and evaluation, were 4,056 MiB and 2,395 MiB respectively. These comparisons cover the first shard of the schedule.

The log records two intermediate builds for attribution. With the new reader and the previous wide exploration path, Folio took 116.15 s (`long4`). The extended address enumerator and aligned gate projection reduced that to 102.23 s (`long5`). The two final runs (`long6` and `long7`) also use the fused wide confidence gradient. The intermediate builds each used one placement.

### Numerical agreement

At identical weights, all **13,761,720** page-slot values matched the reference. Each case checks four slots at every lower query and at the first 8,191 upper queries. Standard mode used 96 rows. Each exploration level used the first 48 rows. All three modes also used six inputs with constant, periodic, unique or random token IDs. The gradient comparison concatenates every active parameter gradient.

| Candidates | Cases | Max absolute loss change | Min gradient cosine | Max relative gradient error |
|---:|---:|---:|---:|---:|
| 64 | 102 | 1.72e-5 | 0.9999960 | 0.2861% |
| 112 | 54 | 1.10e-5 | 0.9999962 | 0.2752% |
| 160 | 54 | 1.34e-5 | 0.9999962 | 0.2771% |

Both reader outputs matched the differentiable reference on the selected pages, local-only input, shared pages and partial pages at the window boundary in both blocks. The largest relative gradient error among these checks was 0.2963% for a BF16 key gradient. Additional tests checked 17,825,792 exploration slots including duplicates and sign ties. The wide ranking tests exercised full lists, holes, tail-only hits and repeated anchors. All chosen IDs and confidence values matched.

After integrating the wide backward path, we reran 16 standard PG19 rows and all six standard stress inputs on 6b594c3 (`final64`). These 22 repeat cases changed zero slots and had a minimum gradient cosine of 0.9999963. The eight repeated ranking checks (`finalrank`) matched every confidence value and had a maximum relative gradient error below 9e-7. The primary counts above exclude these repeats.

### Reproduction

Build the Ascend runtime and install the released training assets first. Rebuild both shared libraries for each revision. Use a fresh output folder for each pair of scratch runs and a fresh directory for each profiler invocation.

```bash
cd runtime
source env.sh
bash kernels/ascend/train/build.sh
python -m kernels.ascend.train.bench 0 folio tiled 192
python -m kernels.ascend.train.bench 1 full tiled 192
python -m kernels.ascend.train.probe_reader 0 --profile /tmp/folio-reader-0
python -m kernels.ascend.train.probe_reader 1 --check
python -m kernels.ascend.train.verify 0 candidates
python -m kernels.ascend.train.verify 0 exploration
python -m kernels.ascend.train.verify 0 rank
python -m kernels.ascend.train.verify 1 full tiled 8
python -m kernels.ascend.train.verify 0 folio tiled 96
for level in 0 1 2; do
    if [ "$level" != 0 ]; then
        python -m kernels.ascend.train.verify 1 folio tiled 48 "$level"
    fi
    python -m kernels.ascend.train.verify 1 folio tiled 6 "$level" stress
done
torchrun --standalone --nproc-per-node=2 --module kernels.ascend.train.parallel folio tiled 192
torchrun --standalone --nproc-per-node=2 --module kernels.ascend.train.parallel full tiled 192
FOLIO_FAST_TRAIN=3 python block60/lm60.py 0 u4 reader-run fresh 2048
FOLIO_FAST_TRAIN=3 python block60/lm60.py 1 full12 reader-run fresh 2048
```

For the simultaneous single-card runs we pinned each process to 16 separate CPU cores. The two-rank run used the combined set of 32 cores. For the earlier reader profile, copy only `probe_reader.py` into the 2d218b1 training package before running it. In the [JSONL](validation/train-910b3-reader.jsonl), `r4` identifies the three-arm crossover, `f6` the repeat and `probe` the isolated reader. The suffix `orig` identifies the older reader. The first crossover and 102 standard validation cases predate changes to the wider exploration path. The 384-step crossover and all 108 wide validation cases use the final training kernels. The parallel-run loss and gradient arrays include four warmups. The step times and communication times exclude them.

### Why 8k and 32k differed in the original streaming benchmark

The 8k resident and 32k streaming benchmarks use different implementations. A [matched crossover](validation/train-910b3-engine-gap.jsonl) measures both on the same inputs at 8k. On the streaming engine, a single 32k tile runs faster per token than a single 8k tile. Giving the streaming engine 32k tokens amortizes fixed work over four times as many input tokens.

| Engine and activation policy | Length | Input tok/s | Wall ms/update | Saved to host MiB/update | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| Specialized resident (`tiled`) | 8k | 190,727 | 42.95 | 0 | 1,862 |
| Stream, keep activations (`keep`) | 8k | 45,695 | 179.28 | 0 | 1,238 |
| Stream, standard offload (`bank`) | 8k | 45,052 | 181.83 | 36 | 1,240 |
| Stream, standard offload (`bank`) | 32k | 65,971 | 496.70 | 2,134 | 3,782 |
| Stream, keep activations (`keep`) | 32k | 85,897 | 381.48 | 0 | 4,358 |

Both boards ran 4 warmups and 12 timed updates per case, with opposite case orders. Each case reset the mixed weights and AdamW at 1e-5. For step i starting at zero, the input begins at row 1024 + 128i in train.bin. The 8k case uses the first of four consecutive rows and 32k attends across all four. Each update supervises all but the first token. The two lengths use the same starting positions. The comparisons at each length use identical token IDs. The table reports pooled single-card throughput and maximum timed allocation.

Each stream run used a single tile the size of the input and an 8 GiB history budget. No prefix replay or device history allocation is needed for one tile. The final tile still uses projection and feed-forward recomputation, host routing and the saved-activation scheduler. The standard policy stages saved tensors starting at 16 MiB. Raising that threshold to 16 GiB isolates the cost of activation offload while retaining the same replay computation. Saved MiB counts the tensors staged to host, excluding return transfers and routing metadata.

In separate single-step profiles at 8k, the resident path had 3,171 host operator records and the streaming path with activations retained had 13,209. The latter builds masks and gathers K/V for 512-query groups, transfers discrete routes through the host and dispatches more of the model as individual operations. The specialized path groups launches, builds addresses directly on the device and uses the matrix sparse reader. Host operator records include nested calls. Profiled times are excluded from the throughput table.

A second, single-board diagnostic kept all activations on the device. At 32k the stream engine reached 87,146 tokens/s. Retaining QKV projections raised this to 91,836. Also retaining feed-forward intermediates raised it to 93,241. Bypassing the saved-tensor hooks then reached 95,849 at 6,576 MiB. At 8k the same progression gave 47,975, 48,539, 48,386 and 55,536 tokens/s. The ablations are cumulative and timed in fixed order. They are throughput diagnostics on card 0 at 8k and card 1 at 32k. The released engine settings remain unchanged.

For length scaling within the standard streaming policy, the 1M endpoint below retains 87.0% of its matched 32k baseline. As a separate comparison across implementations, 57,071 at 1M is 29.9% of the specialized 8k rate above.

### Cross-tile state and history layout

At 1,048,576 tokens, two-block Folio trained at **118,855 tokens/s** per Ascend 910B3, up **2.59%** from `05c2cec`. Mean wall time fell from 9.051 to 8.822 seconds. The new path was faster on 15 of the 16 matched board and input pairs. At the measured 32k rate, 80% retention would require 144,811 tokens/s at 1M, or 7.24 seconds per update.

[Updates and numerical comparisons](validation/train-910b3-carry.jsonl) · [State kernel](../runtime/kernels/ascend/train/state.cpp) · [State derivative](../runtime/kernels/ascend/train/state.py) · [Ledger layout](../runtime/block57/layout57.py) · [Attention replay](../runtime/kernels/ascend/train/stream_matrix.py)

| Run | 32k tok/s | 1M tok/s | Retention | 1M peak GiB |
|---|---:|---:|---:|---:|
| 05c2cec, pooled | 181,929 | 115,852 | 63.68% | 20.52 |
| New, board 0 | 180,740 | 117,360 | 64.93% | 20.37 |
| New, board 1 | 181,288 | 120,389 | 66.41% | 20.37 |
| New, pooled | 181,014 | 118,855 | 65.66% | 20.37 |

**Protocol.** We repeated the [continuous 32k training](#continuous-32k-training) endpoint test with one warmup per board and length, followed by 40 updates at 32k and eight at 1M on each of two independent 910B3s. One board started at 1M and the other at 32k. Board, step, length, input digest and history budget matched the previous run for all 100 records. Rates divide input tokens by summed wall time. Each 1M update differentiates all 1,048,575 targets, including those across tile boundaries, clips gradients and performs one AdamW update. Device synchronization is included. All comparisons use the same 11 GiB history allowance. Host checkpoints at 1M occupy 6,944 MiB per step in both endpoint runs.

**Within-process crossover.** Each board ran both paths at 1M in the same process, resetting the checkpoint and optimizer for each arm. Board 0 started with the new path and board 1 with the previous path. We switched the state scan, history layout and attention functions together, using the same rebuilt native library throughout. With one warmup and four timed updates per arm per board, the previous path reached 117,102 tokens/s and the new path 122,056 (+4.23%). This separate run is excluded from the table.

**Work per token.** We reconstructed Ledger lifetimes from all 40 timed 32k sequences and eight timed 1M sequences. Input digests matched the endpoint records on both boards. The 512-query unions include rows visible to any query in the group. The scheduled widths include padding to a multiple of 64. A standalone 32k update uses four bands. Each tile in a multi-tile update uses one width.

| Mean keys per query | 32k | 1M |
|---|---:|---:|
| Causally visible | 2,786 | 11,433 |
| Union in the query group | 3,262 | 11,941 |
| Scheduled width | 3,749 | 12,173 |

For a first-order estimate, count one multiply-add as two operations. Let P = 16,575,398, d = 256 and W be the scheduled Ledger width. Approximate the parameter products by 6P per token, including the shared output projection. The query-key and attention-value products of two Ledger layers add 2kdW. Here k = 12 covers forward and both input gradients, while k = 14 additionally counts one score recomputation in backward. Add 6kd × 576 for the six padded windows and 2 × 12d × 144 for the two joint readers. The resulting 32k-to-1M work ratio is 69.8–72.1%.

For the 31 replayed tiles, a proxy for the extra parameter products is 2 × (P − 32000d − d² − 3d × 704) × 31/32, about 15.1 million operations per token. This excludes the vocabulary projection and the upper reader output projection and feed-forward stage skipped during the prefix pass. The attention results saved for backward are counted once. Including this replay term gives **64.9–66.7%** throughput retention at equal effective operations per second. This sensitivity estimate omits explicit costs for routing, scans, softmax, transfers and synchronization. It depends on the data, model width and implementation. The measured 65.66% includes those costs.

**What changed.** The step processes 32 tiles of 32,768 tokens. For every token type, the first occurrence in a tile reads its initial state from the previous producer. The fused scan combines that state with the current write in its first stage. Its reverse consumes two independent gradients, one from local reads and the other from later tiles. For each occurrence, the write gradient equals the incoming gradient from future tiles plus the contribution propagated from the following occurrence within the tile. The fused gradient kernel computes the derivatives for the input, rate and initial state together. A separate pilot checkpointed the inclusive states on the host. That increased the payload to 10,664 MiB per update. The final path recomputes those states.

Ledger now gathers position and expiry together. FP32 exactly represents the integer positions through the supported sequence limit. The mask still excludes future and expired rows. Sliding-window replay saves its attention result in head-major order and feeds it directly to the native gradient. The three short pilot comparisons in the record use different step counts and placements. They are excluded from the endpoint figures.

**Checks.** The 64k zero-budget case and the 128k and 1M cases at 11 GiB preserved every selected page slot. At 1M, the loss differed by 1.19e-7 and the relative gradient difference was 0.0197%. The separate scan check uses random initial states, independent gradients on both outputs and reset periods of 1, 33, 1,025 and 32,768 for both the single write gate and four fixed rates. Both forward outputs matched exactly. The largest relative gradient difference was 8.38e-7.

Rebuild the Ascend training library from the runtime directory with CANN loaded, then run the checks and benchmark.

```bash
source env.sh
bash kernels/ascend/train/build.sh
python -m kernels.ascend.train.verify 0 carry
python -m kernels.ascend.train.stream 0 folio check-direct 64 1 0
python -m kernels.ascend.train.stream 0 folio check-direct 128 1 11264
python -m kernels.ascend.train.stream 0 folio check-direct 1024 1 11264
python -m kernels.ascend.train.stream 0 folio direct 1024 9 11264
python -m kernels.ascend.train.stream 0 folio direct 32 41 11264
```

### Continuous 32k training

Across two runs with reversed length orders, Folio averaged **182,605 tokens/s at 32k** and **187,242 tokens/s at 8k**. The 32k throughput reached 97.5% of the 8k rate and improved by 32.2% over the previous direct path. Each 32k update uses a single causal sequence, all 32,767 next-token targets and one optimizer step. The four bands partition queries only. Queries in the last band can read surviving rows from the first.

[Training and layout measurements](validation/train-910b3-bands.jsonl) · [Benchmark](../runtime/kernels/ascend/train/lengths.py) · [State scan](../runtime/kernels/ascend/train/state.cpp) · [Ledger layout](../runtime/block57/layout57.py) · [KV transfer and adjoint](../runtime/kernels/ascend/backward/ledger57.cpp)

| Implementation | 8k tok/s | 32k tok/s | 32k ms/update | 32k peak MiB |
|---|---:|---:|---:|---:|
| Previous direct path at 32k (3d01a0e) | 188,323 | 138,082 | 237.31 | 6,673 |
| Cached geometry, native layout, head-major KV and fused state scan | 193,293 | 171,712 | 190.83 | 6,707 |
| Four widths for Ledger attention | 190,156 | **184,529** | **177.58** | 6,639 |
| Repeat with length order swapped | 184,415 | 180,720 | 181.32 | 6,506 |

Both 910B3s ran independently with opposite length orders. Each case started with the mixed checkpoint and fresh AdamW at 1e-5. Measurements include input transfer, gradient reset, forward, backward, clipping, update and device synchronization. Each board ran four warmups and 40 timed updates per length. Step i starts at PG19 row 1024 + 128i. The 8k path reads the first row and the 32k path reads four consecutive rows. Input digests match across revisions at each length. Rates pool tokens over summed single-board times. All 8k cases use the same resident algorithm. Its peak includes any persistent 32k buffers from earlier work in the process.

**Where the time went.** Fixed positional coefficients and the initial sliding window are reused. A stable counting sort groups repeated token types. The host advances the list of live positions chronologically, exporting expiry values alongside row IDs. The device scan folds the write weights and reset flags into its first stage. Its adjoint traverses the groups in reverse order, avoiding two full tensor reversals. The 32k candidate lookup stays on the device.

Each group of 512 queries requires a different union of causal keys. Across the 40 timed inputs, the average group needed 3,246 keys. Padding every group to the widest one in its sequence required 4,853 columns on average. With four consecutive bands of 16 groups, each rounded to 64 columns, the mean fell to 3,728. This cuts the padded Ledger score area by 23.2% and saves 13.26 ms per update. Shared KV gradients from all bands accumulate into one FP32 buffer before conversion to BF16. The 512-query positional origin, per-query mask, sliding window and sparse reader budget stay fixed.

**Checks.** All 12,058,624 selected page slots matched the reference across four 32k inputs on both boards and one each at 64k, 128k and 1M. The 64k case used zero device history budget. The largest absolute loss difference was 9.54e-7 and the largest relative gradient difference was 0.1265%. For 40 texts and five constructed inputs, the host plan matched stable sorting, live positions, expiries and padding in every group.

**Continuous long-sequence check.** We repeated the earlier [head-major replay](#head-major-ledger-replay) experiment with the same 11 GiB history allowance. Each board ran one warmup per length followed by 40 measured 32k updates and eight measured 1M updates. Board, step, input digest and history limit matched for all 100 records. This separate run uses the streaming benchmark's learning-rate ramp.

| Revision | 32k tok/s | 1M tok/s | Retention | 1M peak GiB |
|---|---:|---:|---:|---:|
| 3d01a0e | 136,528 | 115,705 | 84.75% | 20.49 |
| 05c2cec | 181,929 | 115,852 | 63.68% | 20.52 |

The 32k rate rose 33.3%. The 1M change was +0.13%, with opposite signs on the two boards. Only the first tile reuses the initial layout. The four-band attention and the state scan with zero incoming history apply to single-tile updates. The 32 tiles at 1M share history, propagate gradients across boundaries and replay the prefix. At this new 32k rate, 80% retention would require 145,543 tokens/s at 1M, or 7.20 seconds per step compared with 9.05 measured.

Run from `runtime` after loading CANN, rebuilding with `bash build.sh ascend` and sourcing `env.sh`. Use the published mixed weights and the same `../train.bin` as the streaming benchmark. Each command below describes one independent run.

```bash
python -m kernels.ascend.train.lengths 0
python -m kernels.ascend.train.lengths 1 --reverse
python -m kernels.ascend.train.stream 0 folio check-direct 32 4 11264
python -m kernels.ascend.train.stream 0 folio direct 32 41 11264
python -m kernels.ascend.train.stream 0 folio direct 1024 9 11264
```

### Head-major Ledger replay

At revision `3d01a0e` with an 11 GiB history budget, the two-block model retained **84.75%** of its 32k training rate at 1,048,576 tokens. Throughput at 1M rose by **5.87%** relative to `3def1aa`. The 32k single-tile path has no prefix to replay and follows the same code as before.

[Update records and diagnostics](validation/train-910b3-heads.jsonl) · [Ascend C transfers](../runtime/kernels/ascend/backward/ledger57.cpp) · [Native gradient](../runtime/block57/scatter57.py) · [Forward replay](../runtime/block56/reuse56.py)

![Training throughput and Ledger backward time](validation/train-910b3-heads.png)

| Run | 32k tok/s | 1M tok/s | Retention | 1M peak GiB |
|---|---:|---:|---:|---:|
| Previous, pooled | 137,402 | 109,287 | 79.54% | 20.49 |
| New, board 0 | 135,567 | 114,646 | 84.57% | 20.49 |
| New, board 1 | 137,502 | 116,783 | 84.93% | 20.49 |
| New, pooled | 136,528 | 115,705 | 84.75% | 20.49 |

Each 910B3 ran independently. The two lengths used opposite run orders on the two boards. We checked the input digest, step index, board and history limit against the previous long endpoint test. Each board ran one warmup per length, then 40 updates at 32k and eight at 1M. Timing covers all next-token targets, backward across all tile boundaries, clipping, AdamW and device synchronization. Rates use total tokens divided by summed single-board time. At 1M, the input and retained history remain continuous across all 32 tiles. The pinned checkpoint payload was 6,944 MiB per update.

An additional 8 GiB history-budget control on board 1 measured **109,446 tokens/s** against 103,292 previously on the same three timed inputs. Peak tensor allocation was 17.89 GiB.

**Why layout matters.** The 31 prefix tiles contain two Ledger attention calls each. A tile has 64 groups of 512 queries, each attending to a different set of historical keys. The previous layout packed all heads together per token (BSH). Placing each head's sequence together (BNSD) made the native attention gradient faster. On a group width of 14,208 the gradient call dropped from 23.02 to 19.15 ms. Explicitly transposing inputs and outputs took the combined time to 33.21 ms. The new kernel writes selected K/V rows directly into head-major buffers. Its reverse maps the gradients directly back into compact producer rows. Only the short query side needs separate layout changes.

**Backward measurements.** Device-event intervals in milliseconds, summed over the 62 prefix attention gradients on board 1 after one warmup. The same 1M input was used in each probe. Timings exclude diagnostic tensor comparisons.

| Layout | Expand history | Attention gradient | Merge gradients | Sum |
|---|---:|---:|---:|---:|
| BSH | 147.6 | 1,183.4 | 134.9 | 1,465.9 |
| BNSD with fused transfers | 145.1 | 995.4 | 133.4 | 1,274.0 |
| BNSD with double buffering | 128.9 | 996.3 | 124.7 | 1,250.0 |

The two halves of the on-chip buffer alternate in groups of 16 rows. Explicit events order reads, vector arithmetic and writes before a buffer is reused. Only the positional 32 channels of each 64-channel key undergo scaling and BF16 rounding. Contributions from repeated rows accumulate in FP32.

The endpoint run also uses the new layout for prefix forward attention. A separate board-0 probe measured prefix forward at 2.53 s (previously 2.93), the final tile at 0.28 s (previously 0.29), and prefix replay plus backward at 6.30 s (previously 6.51). These intervals include synchronization between phases and exclude clipping and AdamW.

**Correctness.** Relative to the reference full gradient at fixed weights, the 1M check preserved all 8,388,608 page slots. The relative L2 gradient difference was 0.0198% and the absolute loss difference was 1.5e-07. The 64k zero-budget and 128k checks also preserved all page slots. On ten sampled attention calls the new layout matched the original K/V expansion exactly. The maximum relative error across the query and expanded K/V gradients was 0. The largest relative difference after atomic accumulation was 8.9e-08.

Rebuild the native library from `runtime` with CANN loaded. These commands assume the other Folio kernels and the released training assets are already installed.

```bash
source env.sh
bash kernels/ascend/backward/build.sh
python -m kernels.ascend.train.verify 0 direct
python -m kernels.ascend.train.stream 0 folio check-direct 1024 1 11264
python -m kernels.ascend.train.stream 0 folio direct 1024 9 11264
python -m kernels.ascend.train.stream 0 folio direct 32 41 11264
```

### Prefix replay and backward

The longer endpoint test retained **79.54%** of 32k training throughput on Ascend 910B3. Two-block Folio reached **109,287 tokens/s at 1M** and **137,402 at 32k**, pooled over independent single-board runs. Peak tensor allocation at 1M was 20.49 GiB. The history budget was 11 GiB.

**Matched length sweep.** The seven-length comparison repeats the shorter schedule from `7850a48`. At 1M throughput rose 29.8% with 2.87 GiB more peak device memory. The same-budget comparison below uses 8 GiB for both versions. The short sweep is sensitive to variation in the five 32k steps on each board. Board 0 ran especially slowly at 32k, raising the pooled ratio to 83.65%. We use the longer run for the headline retention.

[Step records and checks](validation/train-910b3-replay.jsonl) · [History policy](../runtime/kernels/ascend/train/stream_bank.py) · [Prefetch](../runtime/block56/plan56.py) · [Routing](../runtime/kernels/ascend/train/stream_matrix.py)

![Throughput and peak allocated device tensors from 32k to 1M](validation/train-910b3-replay.png)

| Length | Previous (8 GiB) tok/s | New (11 GiB) tok/s | New vs 32k | Previous peak GiB | New peak GiB |
|---|---:|---:|---:|---:|---:|
| 32k | 127,992 | 129,514 | 100.00% | 6.59 | 6.42 |
| 64k | 109,401 | 118,780 | 91.71% | 7.31 | 7.30 |
| 128k | 99,207 | 116,257 | 89.76% | 8.29 | 8.73 |
| 256k | 96,467 | 117,862 | 91.00% | 9.93 | 11.09 |
| 512k | 92,622 | 115,272 | 89.00% | 12.79 | 15.23 |
| 768k | 89,016 | 111,984 | 86.46% | 15.38 | 19.08 |
| 1M | 83,492 | 108,335 | 83.65% | 17.62 | 20.49 |

| Board | 32k tok/s | 1M tok/s | Retained |
|---|---:|---:|---:|
| 0 | 123,985 | 107,886 | 87.02% |
| 1 | 135,560 | 108,788 | 80.25% |

**Timing.** Each board trains independently. Each update covers a single causal sequence, including the next-token targets across 32,768-token tile boundaries. At 1M this gives 1,048,575 labels and one AdamW update. Timing starts before gradient clearing and ends after clipping, the optimizer step and device synchronization. We exclude step zero for each length. Board 0 runs 32k, 64k, 128k, 256k and 1M. Board 1 runs 1M, 768k, 512k and 32k. We match board, step number and input digest against the previous sweep. Each board contributes five timed updates at 32k and three per other length it runs. Rates divide total tokens by summed single-board seconds. Peaks use the largest live tensor allocation across measured steps.

**Prefix.** The stream stores each 64-row sliding-window boundary and the smaller filter tails together with their gradients on the device when they fit. This lets the next tile consume those rows in stream order. Histories accessed by host workers still require a transfer barrier. Pinned buffers carry labels and layouts. Each query snapshots its two causal list heads after inserting the record at distance 66. Host workers expand those lists concurrently, preserving 48 lexical and 16 state slots, including holes at duplicates. One int32 offset per page replaces four int64 offsets in the reader map.

**Reverse sweep.** The lower block's residual outputs and both Ledger attention results and softmax statistics permit separate upper and lower backward passes. A second stream stages immutable checkpoints one tile ahead when they reside in host memory. Mutable gradient histories stay on the training stream or follow the host merge dependency. The fused normalization derivative keeps small reductions on device.

For each of the six sliding-window layers, the forward pass saves the BF16 attention output and the two native FP32 softmax statistics on the host. Replay reconstructs Q/K/V and invokes the fused gradient with those saved values. The 11 GiB policy at 1M also stores the lower block's FP32 candidate dot products and ranking intermediates on device on these inputs. This saves the second score computation. The backward kernels still propagate gradients through the query, the historical codes and all 64 scores. At lower budgets the engine recomputes the scores with the original selected slots.

**Where the time went.** On board 0, a separate synchronized 1M probe measured the following intervals over two post-warmup steps. The probe excludes clipping and AdamW. The full 1M updates in the table above averaged 9.68 s.

| Phase | Previous seconds | New seconds |
|---|---:|---:|
| Forward through 31 prefix tiles | 3.90 | 2.93 |
| Last tile including backward | 0.31 | 0.29 |
| Replay and backward through the prefix | 8.20 | 6.51 |

**History budget.** The history limit controls long-lived device allocations. The model, active tile and in-flight transfers also contribute to the peak. At the same 8 GiB budget on board 1, throughput increased by 24.7%. Each budget uses the same three measured inputs per board.

| Run at 1M | Tokens/s | Peak GiB | Host gradient wait ms/step |
|---|---:|---:|---:|
| Board 1, 8 GiB at 7850a48 | 82,846 | 17.61 | 3.21 |
| Board 1, 6.75 GiB | 95,139 | 16.55 | 12.78 |
| Board 1, 8 GiB | 103,292 | 17.76 | 3.14 |
| Both boards pooled, 8.5 GiB | 104,662 | 18.14 | 0.00 |
| Both boards pooled, 11 GiB | 108,335 | 20.49 | 0.00 |
| Both boards pooled, 13.5 GiB | 108,586 | 22.84 | 0.00 |

**Checks.** At fixed weights, the reference replay and the new engine agreed on all 9,961,472 page slots, including empty entries. The 1M comparison alone covers 8,388,608 slots. Across the checks the largest loss difference was 4.8e-07, the smallest gradient cosine was 0.9999995, and the largest relative L2 gradient error was 0.0886%. At 1M the relative error was 0.0212%. The list expansion check splits the input at row 8,193 and compares every ordinal against the original two-queue implementation.

**Longer endpoint check.** To reduce the sensitivity to a few slow 32k steps, each board ran 40 measured updates at 32k and eight at 1M after one warmup per length. Board 0 ran 1M first, board 1 ran 32k first. The 11 GiB history limit delivered **109,287 / 137,402 = 79.54%**. At 1M, peak tensor allocation was 20.49 GiB. The added transfer counters recorded up to 6,944 MiB of pinned host checkpoints per update, including the sliding-window, Ledger and residual tensors. This measures checkpoint payload. Metadata, history rows and the host allocator have separate costs.

| Board | 32k tok/s | 1M tok/s | Retained |
|---|---:|---:|---:|
| 0 | 136,478 | 108,983 | 79.85% |
| 1 | 138,338 | 109,593 | 79.22% |

**Candidate prefetch.** In a second endpoint test the worker also staged both 32k × 64 candidate lists, including the int32 to FP32 conversion, on the checkpoint stream before reverse evaluation. The original producer jobs finish before this worker consumes them. We repeated the same inputs, board order, 11 GiB budget and step counts. At 1M, peak tensor allocation was 20.51 GiB. At 128k and 1M, all selected pages matched the reference. Relative gradient error at 1M was 0.0198%. These records are labeled `staged_ids` and `staged_check`.

| Board | 32k tok/s | 1M tok/s | Retained |
|---|---:|---:|---:|
| 0 | 136,717 | 108,286 | 79.20% |
| 1 | 137,546 | 109,957 | 79.94% |
| Pooled | 137,130 | 109,115 | 79.57% |

The additional prefetch reduced 1M throughput by 0.16% in this comparison. The runtime retains the simpler on-demand candidate transfer.

The short sweep predates the added checkpoint byte counter. The longer test includes that counter. The raw file labels the short sweep `timed`, the longer endpoint check `repeat`, the 13.5 GiB control `large`, and the smaller limits `prefetch` and `budget`. Instrumented probes, warmups and earlier optimization trials are excluded from the reported rates. The rejected sliding-window regrouping changed selected pages.

```bash
# From runtime with CANN and the released training assets installed
source env.sh
bash build.sh ascend
python -m kernels.ascend.train.verify 0 seams
python -m kernels.ascend.train.verify 0 direct
python -m kernels.ascend.train.stream 0 folio check-direct 1024 1 11264
python -m kernels.ascend.train.stream 0 folio direct 32 41 11264
python -m kernels.ascend.train.stream 0 folio direct 1024 9 11264
```

### Direct replay over continuous sequences

At `7850a48`, with the same 8 GiB device history limit, `direct` raised 1M training throughput from **74,194 to 83,492 tokens/s** (+12.5%) on a single 910B3. Peak tensor allocation changes from 18.73 to 17.62 GiB. At 1M it retains 65.2% of the single-tile 32k rate and 76.3% of the two-tile 64k rate. Against the specialized 8k implementation above, it reaches 43.8%.

[Per-step records and checks](validation/train-910b3-direct.jsonl) · [Previous run](validation/train-910b3-matrix.jsonl) · [Candidate matching](../runtime/kernels/ascend/train/match.cpp) · [Replay](../runtime/kernels/ascend/train/stream_matrix.py)

![Throughput and live device tensor memory by sequence length](validation/train-910b3-direct.png)

| Length | Matrix tok/s | Direct tok/s | Speed ratio | Direct vs 32k | Matrix GiB | Direct GiB |
|---|---:|---:|---:|---:|---:|---:|
| 32k | 126,396 | 127,992 | 1.01× | 100.0% | 6.55 | 6.59 |
| 64k | 96,272 | 109,401 | 1.14× | 85.5% | 7.23 | 7.31 |
| 128k | 89,314 | 99,207 | 1.11× | 77.5% | 8.30 | 8.29 |
| 256k | 84,404 | 96,467 | 1.14× | 75.4% | 10.17 | 9.93 |
| 512k | 79,356 | 92,622 | 1.17× | 72.4% | 13.29 | 12.79 |
| 768k | 75,920 | 89,016 | 1.17× | 69.5% | 16.08 | 15.38 |
| 1M | 74,194 | 83,492 | 1.13× | 65.2% | 18.73 | 17.62 |

**What changed.** A host worker maintains the chronological candidate queue while the accelerator computes sliding-window layers. The matcher addresses historical codes by absolute row and accumulates their gradients directly into FP32 history. This removes per-tile remapping, gathering and concatenation of historical codes. The BF16 representation exactly stores the quantized codes (integer multiples of 1/256 between −127/256 and 127/256). If the two code histories and their gradients do not fit, the engine falls back to compact routing. A single tile routes on device and needs no history bank.

During replay the lower block reuses the forward slots and recalculates their confidence against all candidates. A single kernel builds Ledger visibility from position and expiry. Native command groups now submit projection, normalization, feed-forward and alignment operations over 32k tiles.

**Timing.** The same two boards, length order, warmup rule and timed input digests as the matrix run below give 84,148 and 82,846 tokens/s at 1M. The table pools tokens over summed single-board times. Each update includes all next-token targets across tile boundaries, both passes, gradient clipping, AdamW and synchronization. The 32k and 1M endpoints include respectively five and three timed updates per board. Each interior length includes three timed updates on one board. Step zero, pilots and instrumented probes are separate from these rates.

One uninterrupted 1M update takes 12.56 s on average. A separate synchronized probe on card 0 measured 3.90 s for the 31 prefix tiles, 0.31 s for the final tile and 8.20 s for prefix replay and backward, averaged over two updates after warmup. The previous probe measured 4.85, 0.42 and 9.45 s respectively. The probe excludes clipping and AdamW.

**Budget.** The limit covers device history values and gradients. Other tensors contribute to peak allocation. Host memory holds candidate IDs, residual bridges and any history families outside the budget. Each 1M case uses the same three timed inputs. The wait column measures explicit stalls for host gradient merging. Other host operations can overlap accelerator work.

| Board | History limit (GiB) | Tokens/s | Peak (GiB) | Merge wait (ms/step) |
|---|---:|---:|---:|---:|
| 0 | 5.25 | 70,258 | 15.08 | 644.11 |
| 0 | 8 | 84,148 | 17.62 | 0.56 |
| 1 | 6.75 | 82,815 | 16.40 | 0.54 |
| 1 | 8 | 82,846 | 17.61 | 3.21 |
| 1 | 8.5 | 87,664 | 17.87 | 0.59 |

In a separate 8 GiB pilot on board 1, the same inputs reached 87,735 tokens/s. The 8.5 GiB result lies within the run-to-run variation at 8 GiB.

At 1M the two address-code and FP32 gradient arrays require 2,790 MiB in total. Two sets of historical reader KV and their BF16 gradients add 3,968 MiB. The 6.75 GiB limit admits both sets. At 5.25 GiB, both reader gradient arrays reside on the host.

**Checks.** Across 10 fixed-weight comparisons with `deep`, all 21,233,664 page slots agreed. These counts include repeated inputs and checks with reduced budgets. Maximum loss difference was 9.5e-07, minimum gradient cosine 0.9999992 and maximum relative gradient error 0.124%. At 1M with the 8 GiB limit, relative gradient error was 0.0199%. Separate checks matched visibility at four widths, candidate scores and fixed-slot confidence exactly. Six 8k regression inputs preserved every selected page.

```bash
# From runtime with CANN loaded and released training assets installed
source env.sh
bash kernels/ascend/train/build.sh
python -m kernels.ascend.train.verify 0 direct
python -m kernels.ascend.train.verify 0 folio tiled 6
python -m kernels.ascend.train.stream 0 folio check-direct 64 1 0
python -m kernels.ascend.train.stream 0 folio check-direct 1024 1 8192
python -m kernels.ascend.train.stream 0 folio direct 32 6 8192
python -m kernels.ascend.train.stream 0 folio direct 1024 4 8192
```

### Matrix readers over continuous sequences

The `matrix` training path reaches **126,396 tokens/s at 32k** and **74,194 at 1M** per 910B3. Both lengths use one uninterrupted sequence and one gradient update. The 1M rate is 58.7% of 32k, 77.1% of 64k and 38.9% of the specialized 8k measurement above. The earlier `bank` path retained 87.0% against a slower 32k baseline. All three paths remain available.

[Step records and checks](validation/train-910b3-matrix.jsonl) · [Matrix reader and routing](../runtime/kernels/ascend/train/stream_matrix.py) · [Previous measurements](validation/train-910b3-banks.jsonl)

![Single-card training rate and peak allocated memory by length](validation/train-910b3-matrix.png)

| Length | Previous tok/s | Matrix tok/s | Speedup | Relative to 32k | Previous peak GiB | Matrix peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| 32k | 65,567 | 126,396 | 1.93× | 100.0% | 3.53 | 6.55 |
| 64k | 66,842 | 96,272 | 1.44× | 76.2% | 4.79 | 7.23 |
| 128k | 66,230 | 89,314 | 1.35× | 70.7% | 5.98 | 8.30 |
| 256k | 65,432 | 84,404 | 1.29× | 66.8% | 8.05 | 10.17 |
| 512k | 62,805 | 79,356 | 1.26× | 62.8% | 10.76 | 13.29 |
| 768k | 60,515 | 75,920 | 1.25× | 60.1% | 13.49 | 16.08 |
| 1M | 57,071 | 74,194 | 1.30× | 58.7% | 15.99 | 18.73 |

**What changes at 64k.** One 32k tile fits in the active graph. Its four groups of 8,192 queries share one KV bank and one causal address space. The NPU visits the four address slabs newest first, preserving duplicate holes and both candidate quotas. At 64k and above, the host maintains the ordinal queues across tiles. Earlier tiles run a checkpoint pass, then replay in reverse to propagate gradients from later reads. The replay uses the saved Ledger attention output and softmax statistics. The final tile retains its activations. A separate 1M probe measured 4.85 s for the 31 prefix passes, 0.42 s for the final tile and 9.45 s for prefix replay and backward, averaged over two updates after warmup. These intervals include synchronization at phase boundaries and exclude clipping and the optimizer. On the six uninstrumented 1M updates, total device-synchronized wall time averaged 14.13 s. Host gradient merging took 45 ms on average, including work overlapped with device execution. Explicit waits for that merge averaged 0.76 ms.

**Gradient path.** The reader carries absolute distances separately from compact KV row offsets. All four query groups add local and remote KV gradients into the same FP32 allocation before the BF16 cast. The local filters preserve seven rows, the attention window preserves 64, and the state scan imports the previous occurrence of each active token. The scan performs five doubling stages per launch. The two modules keep their continuous residual connection, and each tile except the last predicts the first token of the next tile.

**Protocol.** Both boards repeated the 32k and 1M endpoints in opposite order. Card 0 reached 126,404 and 73,428 tokens/s at these endpoints, and card 1 reached 126,388 and 74,976. The table divides total input tokens by summed synchronized wall time. Each length starts from the released mixed weights with fresh optimizer state in a shared process per board. Discard step zero of each run. Each endpoint has five timed updates per board at 32k and three per board at 1M. Card 0 measured 64k through 256k, card 1 measured 512k and 768k, with three timed updates each. All timed input digests match the earlier `bank` runs at the corresponding lengths and steps. Wall time covers gradient clearing, transfers, forward, backward, clipping and AdamW. Peak is the largest live tensor allocation during timed steps. The 8 GiB cap covers device history and its gradients only.

Reducing the cap to 5.25 GiB on card 1 gave 68,290 tokens/s at 16.09 GiB peak, compared with 74,976 at 18.73 GiB on the same board at 8 GiB.

**Checks.** At fixed weights the streamed `deep` reference and `matrix` agreed on 10,747,904 page slots across three 32k inputs, one 64k input with the device history budget set to zero, one 128k input and one 1M input. The largest absolute loss change was 4.8e-07, minimum gradient cosine 0.9999991 and maximum relative gradient error 0.122%. Separate tests matched all 1,048,800 local-filter gradient elements for integer-valued BF16 inputs and all 8,388,608 candidate slots across four repetition patterns. Eight 8k regression inputs also preserved every selected page.

```bash
# From runtime, with the released training assets installed
source env.sh
bash kernels/ascend/train/build.sh
python -m kernels.ascend.train.verify 0 seams
python -m kernels.ascend.train.verify 1 folio tiled 8
python -m kernels.ascend.train.stream 0 folio check-matrix 32 3
python -m kernels.ascend.train.stream 0 folio check-matrix 64 1 0
python -m kernels.ascend.train.stream 0 folio check-matrix 128 1
python -m kernels.ascend.train.stream 0 folio check-matrix 1024 1
python -m kernels.ascend.train.stream 0 folio matrix 32 6
python -m kernels.ascend.train.stream 0 folio matrix 1024 4
python -m kernels.ascend.train.stream 1 folio matrix 1024 4 5376
```

### Long training with a capped device cache

The two-block model retains **87.0%** of its 32k training rate at 1,048,576 tokens with an 8 GiB replay cache budget. It processes 57,071 tokens/s per board at 1M, up 45.1% from the previous endpoint rerun. The 32k rate also rises, from 63,577 to 65,567 tokens/s. The 1M peak tensor allocation increases from 8.73 to 15.99 GiB. The budget covers cached history and its gradients. Activations, temporary buffers and model state occupy additional space.

[Step records](validation/train-910b3-banks.jsonl) · [History allocation](../runtime/kernels/ascend/train/stream_bank.py) · [Gather and merge kernels](../runtime/kernels/ascend/train/stream_rows.cpp)

| Single-card run | 32k tok/s | 1M tok/s | Retention | Mean seconds per 1M update |
|---|---:|---:|---:|---:|
| Card 0, 32k first | 65,937 | 56,327 | 85.4% | 18.62 |
| Card 1, 1M first | 65,201 | 57,835 | 88.7% | 18.13 |
| Pooled | 65,567 | 57,071 | 87.0% | 18.37 |

The two 910B3s ran independent processes with disjoint CPU sets on one host. Each endpoint used a fresh process and the same input digests, labels, clipping, optimizer and warmup protocol as the previous endpoint rerun. Timing includes a complete update with one loss over all next-token targets and one optimizer step. The pooled calculation divides total tokens by summed wall time. The six timed 1M steps took 17.88–18.68 s. Each intermediate length below used card 1 in a separate sweep with one warmup and three timed steps per length.

![Training throughput by sequence length and device memory at one million tokens](validation/train-910b3-banks.png)

| Length | Input tok/s | Relative to 32k | Peak allocated GiB |
|---|---:|---:|---:|
| 32k | 65,567 | 100.0% | 3.53 |
| 64k | 66,842 | 101.9% | 4.79 |
| 128k | 66,230 | 101.0% | 5.98 |
| 256k | 65,432 | 99.8% | 8.05 |
| 512k | 62,805 | 95.8% | 10.76 |
| 768k | 60,515 | 92.3% | 13.49 |
| 1M | 57,071 | 87.0% | 15.99 |

A fixed local window and a fixed page budget bound reader work per token. The Ledger key union grows as more token types appear. With 32k tiles, moving from one to 32 tiles also introduces prefix replay, irregular row transfers and cross-tile gradient accumulation. The new kernels gather the historical keys and values together, apply the positional factor in the same pass and merge gradients into compact producer rows. Candidate scoring runs in groups of 8,192 queries against the original history. The replay of the lower module reuses its saved selection. This preserves the cross-tile attention graph.

The allocator prioritizes both modules' address codes, reader KV, reader gradients and then live state and Ledger rows. Each family that fits stays resident for the update. Remaining data uses the existing pinned-RAM path. A reader may keep values on device and accumulate gradients asynchronously on the host. At 1M the 8 GiB setting used up to 7,830 MiB for history and gradients. Longer or more diverse inputs can spill additional families to RAM. This bound applies to the device cache alone. Host memory grows with the sequence.

| Budget MiB | Device history MiB | Timed 1M steps | Input tok/s | Relative to pooled 32k | Peak allocated GiB |
|---:|---:|---:|---:|---:|---:|
| 2,400 | 2,325 | 1 | 45,210 | 69.0% | 10.75 |
| 4,352 | 4,309 | 3 | 52,098 | 79.5% | 12.72 |
| 5,376 | 5,301 | 3 | 55,074 | 84.0% | 13.69 |
| 8,192 | 7,830 | 6 | 57,071 | 87.0% | 15.99 |

The smaller budgets are single-board diagnostics. The 2,400 MiB result is one timed step on card 1. The 4,352 and 5,376 MiB runs used cards 0 and 1 respectively after a same-weight check, with one optimizer warmup each. At 32k the entire input fits in a single tile and the history allocation is zero for all budgets. The device peak is the maximum allocated tensor memory after warmup. It excludes allocator reservations, the CANN runtime and host RAM.

At 1M, all 8,388,608 selected positions (including empty slots) matched the deep replay reference in each of 4 same-weight checks on the first input. The largest relative L2 difference in the full parameter gradient was 0.012%. The largest absolute loss difference was 1.19e-07. The records also include shorter checks with partial and zero device history. The initial endpoint and length sweeps preceded the option to store reader values and gradients separately. Their 8 GiB budget fits both for all measured inputs.

The final allocator at 1867d2d was checked again on card 1 with 8 GiB at 1M. One update after warmup took 17.735 s. This repeat is recorded separately from the crossover. The shared scoring code also passed all eight 8k resident regression cases with zero changed addresses.

Run from `runtime` after the Ascend build. The last argument is the device history budget in MiB. Zero selects host storage with the new kernels. The original `deep` mode remains available.

```bash
python -m kernels.ascend.train.stream 0 folio check-bank 1024 1 8192
python -m kernels.ascend.train.stream 0 folio bank 32 6 8192
python -m kernels.ascend.train.stream 0 folio bank 1024 4 8192
```

### Earlier 1M replay baseline

The [endpoint rerun](validation/train-910b3-retention.jsonl) uses the 32k-chunk RAM replay engine on the checkout at a11e076. The 8k resident training kernels run a different workload. Retention here divides the 1M rate by the 32k rate within each training implementation.

| Training run | 32k tok/s | 1M tok/s | Retention |
|---|---:|---:|---:|
| [Paper](../paper/sections/train.tex) | 43,918 | 33,655 | 76.6% |
| Earlier deep replay sweep | 56,720 | 40,358 | 71.2% |
| Endpoint rerun, card 0 | 62,887 | 38,566 | 61.3% |
| Endpoint rerun, card 1 | 64,283 | 40,121 | 62.4% |
| Endpoint rerun, pooled single-card rate | 63,577 | 39,328 | 61.9% |

Two separate jobs shared one host with disjoint CPU sets. Card 0 ran 32k then 1M and card 1 reversed the order. Each fresh process took one warmup, followed by five measured steps at 32k or three at 1M. The per-step input digests matched the earlier deep sweep. The earlier 1M sweep used one board. These are separate runs with different host loads. The pooled rate divides total timed input tokens by the sum of the elapsed times. With 32k fixed at 63,577 tokens/s, 75% retention requires 47,683 tokens/s at 1M, or 4.67 seconds less per update.

In the layout records, `live` counts visible Ledger keys per query using the original expiry rule. Each group of 512 queries shares a key union. The actual layout pads all 64 groups per chunk to their largest union rounded up to a multiple of 64. Mean live keys grew from 2,812 to 11,604 and padded width grew from 5,043 to 12,348. Independent 64-column rounding per group would reduce the 1M width to 12,143. This is a layout calculation only. The first 31 chunks at 1M also require replay during backward.

Run the following in separate processes on each board, reversing the order on the second board.

```bash
python -m kernels.ascend.train.stream 0 folio deep 32 6
python -m kernels.ascend.train.stream 0 folio deep 1024 4
```

## Earlier 8k training with fused indexing (2d218b1)

The `tiled` path at 2d218b1 reached **138,765 input tokens/s per card** on Ascend 910B3. It keeps the two-block architecture, Split Horizon coefficients, 32k vocabulary, all 8,191 next-token targets and the original training schedule. It runs on the accelerator throughout the step. The long host-replay and SSD decode paths use separate kernels.

[Raw timings and checks](validation/train-910b3-index.jsonl) · [Address selection](../runtime/kernels/ascend/train/address.py) · [State statistics](../runtime/kernels/ascend/train/moments.cpp) · [Sparse matching](../runtime/kernels/ascend/train/match.cpp)

### Update time

Both boards ran both 8k implementations in opposite orders, using the same mixed checkpoint and one PG19 train00 row per update. Each fresh process took four warmups followed by 128 measured updates on rows 4–131. Wall time includes input transfer, gradient clearing, forward, backward, gradient clipping, fused AdamW at 1e-5 and synchronization. The pooled single-card rate divides all timed tokens by total elapsed time across both cards. Peak is the larger maximum allocated tensor memory.

| Folio implementation | Card 0 tok/s | Card 1 tok/s | Pooled tok/s | Forward ms | Backward ms | Clip + update ms | Wall ms | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Queued layers (3a1b3d1) | 127,133 | 128,095 | 127,612 | 32.13 | 29.95 | 1.85 | 64.19 | 1,744 |
| Fused indexing | 138,097 | 139,439 | **138,765** | 29.08 | 27.90 | 1.80 | 59.04 | 1,744 |

The update saves 5.16 ms and increases throughput by **8.74%**. Two 910B3s reached **263,220 tokens/s** (1.90×) over 128 synchronized steps after four warmups. Each rank processed a different 8,192-token row. Gradient synchronization and clipping took 4.09 and 4.04 ms. The final packed parameters were identical across ranks. The wall-clock comparison above uses one synchronized step at a time. The sustained training run below synchronizes at logging intervals.

### Index computation

- Both Ledger blocks reuse the token permutation and adjacent occurrence flags. In each 64-query tile the first row's visible keys and the next 63 positions form the union. Reusing the first mask row avoids a second visibility calculation. Individual queries retain their original causal masks.
- The native queue submits normalization, projections and eight local taps together. The two alignment projections share one normalized input. Ascend C computes the write and alignment statistics and their gradients in FP32. The forward reductions fold 96 channels in the same order as the reference.
- One 64-bit word identifies occupied slots per candidate tile. Empty tiles skip the dot products. Live bits drive loads and gradient writes, preserving holes and the original candidate ordinals. Vector arithmetic stops at the last occupied slot. The first block combines distinct-page selection and confidence retrieval after the original three-way projection and log-softmax. Exploration retains every 112- or 160-slot list.

### Numerical checks

At equal weights, 8,781,288 selected slot values agreed with the original reference across 134 Folio cases. These include all four slots for each lower query and the first 8,191 upper queries. Loss and gradient comparisons cover all active parameters. The exploration checks reuse the first 16 PG19 rows at each level.

| Cases | Count | Max absolute loss difference | Min gradient cosine | Max relative gradient error |
|---|---:|---:|---:|---:|
| Standard | 96 | 2.58e-5 | 0.9999958 | 0.284% |
| Exploration 1 | 16 | 2.10e-5 | 0.9999962 | 0.274% |
| Exploration 2 | 16 | 2.72e-5 | 0.9999967 | 0.266% |
| Constant, periodic, unique and random IDs | 6 | 1.53e-5 | 0.9999992 | 0.132% |

The isolated candidate check covers empty lists, only the first or last slot, interior holes, all slots and repeated addresses. Similarities, chosen pages, confidences and query-side gradients matched exactly. The maximum relative gradient error over the table was 5.24e-7 for repeated addresses, where updates use atomic additions.

A separate eight-step event probe measured 0.63 ms for candidate matching forward and 0.59 ms for its gradient, down from 1.67 and 1.44 ms in the [preceding probe](validation/train-910b3-tiled.jsonl). The entire routing forward measured 4.59 ms including matching. Features and state together took 10.31 ms. Both sparse readers together took 4.86 ms in forward and 6.52 ms in backward. These probes include instrumentation and nested intervals.

### Sustained training

Both Folio runs started from the same random weights (seed 3501), used the full 40,960-step learning-rate schedule and paused at update 2,048. Each consumed 16,777,216 input tokens from the first PG19 shard. The rolling token digests agreed at every logged update. The earlier queue ran on card 0 and the new code on card 1. This longer run used one placement per implementation. The shorter crossover above controls for placement.

The trainer synchronizes at logging boundaries. Rates below include the initial step and exclude validation and checkpoint I/O. Each stage uses elapsed training time across the entire interval.

| Updates | Candidate slots | Previous tok/s | Fused tok/s | Gain |
|---|---:|---:|---:|---:|
| 1–500 | 160 | 85,511 | 93,520 | +9.37% |
| 501–1,250 | 112 | 99,262 | 105,966 | +6.75% |
| 1,251–2,048 | 64 | 129,243 | 139,022 | +7.57% |
| 1–2,048 | All | 104,610 | 112,749 | +7.78% |

Training time fell from 160.378 s to 148.802 s. Both runs reached a process-wide peak of 4,056 MiB including the exploration phase. Validation uses the same 32 development rows at all five steps. The two trajectories can diverge as finite-precision gradient differences accumulate. These measurements cover one paired seed.

| Development PPL | 100 | 500 | 1,024 | 1,250 | 2,048 |
|---|---:|---:|---:|---:|---:|
| Queued layers | 4429.99 | 317.14 | 177.61 | 147.22 | 110.89 |
| Fused indexing | 4430.05 | 317.04 | 176.77 | 146.94 | 110.05 |

### Run the 2d218b1 version

After the initial Ascend build, rebuild both the queue and the device kernels when changing revisions. For the earlier arm use the training code at commit `3a1b3d1`. Each arm runs in a fresh process. The two-card command runs separately.

```bash
cd runtime
source env.sh
bash kernels/ascend/train/build.sh
python -m kernels.ascend.train.bench 0 folio tiled 128
python -m kernels.ascend.train.verify 0 candidates
python -m kernels.ascend.train.verify 0 folio tiled 96
python -m kernels.ascend.train.verify 0 folio tiled 6 0 stress
python -m kernels.ascend.train.verify 0 folio tiled 16 1
python -m kernels.ascend.train.verify 0 folio tiled 16 2
python -m kernels.ascend.train.verify 1 full tiled 8
torchrun --standalone --nproc-per-node=2 --module kernels.ascend.train.parallel folio tiled 128
FOLIO_FAST_TRAIN=3 python block60/lm60.py 1 u4 pilot-index pilot
FOLIO_FAST_TRAIN=3 python block60/lm60.py 1 u4 sustained-index fresh 2048
```


## Earlier 8k results at 3a1b3d1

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

Both checkpointed language trainers completed a separate four-step pilot from random initialization, evaluated two development rows and saved a resume checkpoint. The Folio pilot exercised exploration levels 2, 1, 0, 0.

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
