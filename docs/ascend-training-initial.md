# Where the 8k training time goes on an Ascend 910B3

Folio-Mixed improved from **47,043 to 59,399 input tokens/s** in a two-device crossover. The fused full-attention control reached **108,425 tokens/s**. The comparison measures single-device updates with resident history. SSD decoding and the paper's long-sequence training with host replay use separate engines.

## Paired results

Each board ran every configuration, in opposite order. Each run started from the respective public mixed checkpoint, then consumed the first 24 distinct 8,192-token rows of PG19 train00 with 8,191 next-token labels per row. Four warmup updates precede twenty synchronized measurements. Both models use BF16 projections, all 32,000 vocabulary classes, unit gradient clipping and fused AdamW with learning rate 1e-5. The input starts in host memory. Timings include the transfer. Data loading, initialization, validation and profiling are outside the measured interval.

| Model and path | Card 0 tok/s | Card 1 tok/s | Pooled tok/s | Forward ms | Backward ms | Clip + update ms | Wall ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Folio base | 46,121 | 48,002 | 47,043 | 67.44 | 100.23 | 5.73 | 174.14 |
| Folio fast | 59,906 | 58,900 | 59,399 | 64.36 | 71.00 | 1.92 | 137.92 |
| Full base | 96,930 | 101,754 | 99,284 | 40.47 | 37.91 | 3.24 | 82.51 |
| Full fast | 103,663 | 113,646 | 108,425 | 35.27 | 37.92 | 1.73 | 75.55 |

Pooled throughput divides the total number of input tokens by the sum of measured times. These are per-card rates. NPU events delimit the three phases. The forward interval includes zeroing gradients and the vocabulary projection's internal gradient calculation. Wall time also covers synchronization and metrics. A separate 100-step Folio run reached 61,442 tokens/s.

[Raw measurements](validation/train-910b3.jsonl) include each step in milliseconds, loss and pre-clip norm, peak allocated MiB, four gradient comparisons per model, and instrumented probes. The initial exploratory runs use 10 timed steps on the earlier code. The paired runs share the updated remote-value vector kernel and int32 expiry comparison. Both full-attention paths use 8,192-query fused causal attention with Split Horizon. Both base paths use head54 with 512-row tiles. Both fast paths use 2,048-row fused loss tiles and combined gradient clipping. Folio also switches to vectorized candidate gradients, avoids a redundant index offset for batch one and parallelizes the three-channel gate reduction.

## Why sparse work can still be slower

For rows 4 through 23, each Ledger layer has a mean of 9,768,748 legal query-key pairs. Count each source from its position through the later of its replacement and its 64th successor, clamped to the end. Count the replacement query itself. Twelve full layers have 402,702,336 pairs per sequence. Two Ledger layers, six local layers and two readers with at most 81 rows have at most 24,047,000 on average, rounding the reader budget up to all 8,192 queries. These counts omit the head dimension. Two mechanisms reduce the realized savings.

1. **Masked work.** The resident Ledger kernel accepts two 8,192 by 8,192 score domains. Each sliding layer submits tiles of 512 queries by up to 576 keys. A causal mask controls visibility while the kernel still has to schedule tiles. The exposed shape bounds the work submitted. Hardware may skip subtiles. A compact variant passed exact visibility checks but changed discrete route choices after BF16 reductions. We retained the original attention layout.
2. **Shared work.** With one multiply-add counted as two FLOPs, approximate QK and AV training work by 12 times width times legal pairs. This gives 1,237 GFLOPs for full attention and up to 74 for Folio. Vocabulary projection costs about 403 GFLOPs for either model. QKV, output and gated FFN projections cost approximately 416 and 395 GFLOPs respectively. This partial accounting excludes routing, state updates, normalization, masked work, memory traffic and rematerialization. The resulting 2.36 ratio describes only these idealized dense products.

The initial CANN trace recorded two MatMulV2 tasks of 15.33 and 15.32 ms immediately after the gate softmax backward. Each 3 by 3 weight gradient contracts approximately 524,288 candidate rows. A separate run changing that contraction alone to batched partial products reduced the step from 180.01 to 147.10 ms. The final version sums parallel outer products. In its trace the longest task with the same MatMulV2 name took 0.64 ms. The two traces recorded 3,297 and 2,840 kernel-detail entries. Trace entries include backend implementation tasks. Profiler overhead and gaps between recorded tasks make them unsuitable for inferring an absolute device idle percentage.

Separate event probes on the fast path measured 15.63 ms for six local layers and reader projections, 12.31 ms for the two sparse readers, 11.78 ms for routing, 6.84 ms for Ledger attention layers, 5.84 ms for token-state updates and 3.55 ms for the training head. These are forward regions. Routing includes the 3.44 ms bucket lookup. Nested events in the raw log overlap their parents. The next optimization targets are the sparse reader and route, including their backward passes.

## Correctness and reproduction

At identical weights, four sequences gave zero changed output slots across both Folio selectors (262,128 slots including empty ones). Maximum absolute loss difference was 1.44e-6 or less. The lowest full-gradient cosine was 0.9999971 for Folio and 0.9999945 for full attention. BF16 gradient accumulation order changes with vocabulary tiling. These short checks evaluate implementation consistency. Each model also completed a separate four-update from-scratch pilot, validation and checkpoint save.

Follow the [Ascend environment guide](reproduce.md) and fetch both mixed checkpoints and LM data. Inside runtime, after sourcing the vendor environment, rebuild the libraries, including the new vocabulary kernel. A previously built tree only needs the two build commands below. Use a fresh directory for the pilot.

```bash
source env.sh
bash block53/ascend/build.sh
bash kernels/ascend/train/build.sh
python -m kernels.ascend.train.ce 0
python -m kernels.ascend.train.verify 0 folio
python -m kernels.ascend.train.verify 1 full
python -m kernels.ascend.train.bench 0 paired forward 20 &
first=$!
python -m kernels.ascend.train.bench 1 paired reverse 20
wait "$first"
python -m kernels.ascend.train.parts 0 fast
python -m kernels.ascend.train.bench 0 folio fast 100
FOLIO_FAST_TRAIN=1 python block60/lm60.py 0 u4 pilot-fast pilot
FOLIO_FAST_TRAIN=1 python block60/lm60.py 1 full12 pilot-fast pilot
```

A fifth argument to a single-model benchmark selects an output directory for a separate profiled step. The new path is opt-in for the language trainer. The original address exploration schedule runs during early Folio training. The fused loss expects dense, valid next-token labels only. Resume using the same source revision and training mode.
