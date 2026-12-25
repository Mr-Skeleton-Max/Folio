# Folio

**Scaling Context Beyond GPU Memory with SSD-Backed Sparse Attention**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25587950.svg)](https://doi.org/10.5281/zenodo.25587950)
[![Checkpoints](https://img.shields.io/badge/Hugging%20Face-6%20checkpoints-ffd21e)](https://huggingface.co/1i23uy419234102/Folio)
[![Data](https://img.shields.io/badge/Hugging%20Face-training%20%26%20evaluation-ffd21e)](https://huggingface.co/datasets/1i23uy419234102/Folio-Data)
[![License](https://img.shields.io/badge/code-Apache%202.0-blue)](LICENSE)

How much history must a model read to generate one token? Folio stores the index and deep key–value archive on SSD. Each block predicts two addresses, ranks at most 64 candidate records and fetches up to four KV pages. Three local attention layers run while the pages are in flight. The two-block model reads **at most 80 KiB per decoding step**, including index maintenance.

[Read the paper](paper/Folio_Preprint_v1.pdf) · [Reproduce the experiments](docs/reproduce.md) · [Kernels for Ascend, CUDA and Metal](runtime/kernels/README.md) · [Inspect the architecture](runtime/block51/residual51.py) · [Trace a disk read](runtime/block53/stream53.py)

![Folio architecture and the pages read by one query](docs/Folio-architecture.png)

## Results

| Experiment | Folio | Full attention |
|---|---:|---:|
| 8k, exact 64-token passages | 97.75% | 38.48% |
| 8k, five-source voting groups | 96.39% | 6.54% |
| PG19 perplexity after 335.5M input tokens | 39.49 | 39.95 |
| 1M, decode tokens/s | 54.39 | 23.15 |
| 1M, peak active tensor memory during decode | 351 MiB | 13,074 MiB |
| 1M, training tokens/s | 33,655 | 2,666 |

The first two rows use the mixed curriculum. A single wrong token fails a passage. The language row uses separate language-only training. The hardware rows measure a single Ascend 910B3. Decoding uses Folio-Joint and Full-LM with matched token inputs. Training uses the two mixed checkpoints with host-memory replay for Folio and fused causal attention for the baseline. Table 14 separates prefill from decoding. At 1M the full-attention baseline finishes the complete prefill-plus-decode stream sooner.

At 1M, masking reads beyond 128k raises perplexity on all seven endings of one book. Folio-Joint completes 43 of 64 passages on the fixed panel and 3 of 16 on a different growing stream. The conditional test scores 0 of 128 pairs even with both options available. See Tables 3, 21 and 22 for the protocols and [the inputs](https://huggingface.co/datasets/1i23uy419234102/Folio-Data).

## Quick start

Run these commands at the repository root with Python 3.10 or later. The first command checks the published results against the included snapshots using only the standard library.

```bash
python3 paper/data/check.py
python3 -m pip install numpy huggingface_hub
python3 fetch.py mixed
python3 runtime/inspect_copy.py
```

The last command reconstructs 1,024 held-out passages and verifies the 65,536 target labels on CPU. Choose one backend below.

### NVIDIA CUDA and Apple Silicon

Install PyTorch for your device and a C++17 compiler. CUDA also requires nvcc. The MPS build compiles Metal shaders through PyTorch. Both ports load the published Folio checkpoints, support gradient updates and stream the index and KV from disk.

```bash
cd runtime
source env.sh
device=cuda  # set device=mps on macOS
bash build.sh "$device"
python3 -m kernels.check "$device"
python3 -m kernels.evaluate "$device" --texts 64
python3 -m kernels.check_stream "$device" --direct
```

[Training and benchmark commands](runtime/kernels/README.md#resident-training) · [Kernel map and generation example](runtime/kernels/README.md) · [Port validation and tested configurations](docs/backends.md)

### Ascend 910B

[Post-release training kernels and timings](docs/ascend-training.md) cover 8k pretraining, two-device data parallelism and host replay up to 1M. The table above retains the original paper measurements.

With a matching PyTorch, torch_npu and CANN environment, run the original experiments from the repository root.

```bash
cd runtime
source env.sh
bash build.sh
python evaluate.py 0
```

Use `python3 fetch.py joint` from the repository root for the SSD path or `python3 fetch.py all` for all six checkpoints and the experimental inputs. The [reproduction guide](docs/reproduce.md) covers native dependencies, training, SSD setup and the matched baselines. The paper's long-sequence training with host-memory replay uses Ascend. The CUDA and MPS training paths keep activations on device.

## Citation

```bibtex
@misc{li2026folio,
  author = {Li, Yuyue},
  title = {Folio: Scaling Context Beyond {GPU} Memory with {SSD}-Backed Sparse Attention},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25587950},
  url = {https://doi.org/10.5281/zenodo.25587950}
}
```

Folio builds on [Ledger](https://github.com/Mr-Skeleton-Max/Ledger). Code and weights are released under [Apache 2.0](LICENSE). The [preprint](https://zenodo.org/records/25587950) is CC BY 4.0. Bundled TeX dependencies retain their original notices. The dataset card credits [PG19](https://github.com/google-deepmind/pg19) and documents the transformations.
