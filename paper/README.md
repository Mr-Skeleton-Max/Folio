# Folio: Scaling Context Beyond GPU Memory with SSD-Backed Sparse Attention

Yuyue Li · Preprint 1.0.0 · December 24, 2026

This archive contains the manuscript, figures, experiment snapshots and numerical checks. Model weights, training software and original corpora are managed separately.

## Build

Run `make` from the extracted directory with TeX Live, latexmk and GNU Make installed. The build writes `output/pdf/Folio_Preprint_v1.pdf`. All required plots are included.

Run `python3 data/check.py` with the Python standard library to check the SHA-256 digests in `data/SHA256SUMS`, compare reported numbers with the stored observations and match the bibliography to the citations. This checks existing results without launching training.

Optional commands to regenerate the plots and export the architecture diagram are `python3 figures/plots.py` (NumPy and Matplotlib) and `python3 figures/export.py` (PyMuPDF, after building the paper).

## Reading the data

Numbers in filenames refer to experiments. Use the table numbers in the paper to distinguish model, training curriculum, history and evaluation protocol.

- Table 1 uses `copy_controls.json` for the independent 12-layer copying controls.
- Table 2 draws from `48_held.csv` and `52_held.csv`. In `52_copy64.csv`, each row gives token and passage counts on one text. The four systems in table order are full12, late, double and identity. Table 6 uses the separate intervention panel in `48_ablation.csv`.
- The PG19 training runs are in `60_training.csv`. Files starting with 62, 64 and 65 cover joint training and long-context tests. Table 3 holds the passages fixed. Table 22 tests generation and replay in a growing stream.
- Figure 4 uses the paired decoding and training measurements from experiments 70 and 74. The individual update records are in `74_steps.csv`.
