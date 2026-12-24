# Experiment matrix — diagnostic runs

**Goal:** prove the PTM model is really learning (results aren't noise/fake) before the full faithful run.

**Protocol:** `Model/run_experiment.py` on a **fixed 200-student slice** (`SLICE_SEED=42`),
**15 epochs** each (fixed, no early stopping, so curves are comparable). Each run writes
`reports/<name>.json` + `reports/<name>.md`.

| # | name | batch | seed | purpose | status |
|---|------|-------|------|---------|--------|
| 1 | s42_b32_n200 | 32 | 42 | baseline + confirms RAM fix | done — roc_auc 0.6395 |
| 2 | s1_b32_n200  | 32 | 1  | seed replication | done — roc_auc 0.5658 (low outlier) |
| 3 | s2_b32_n200  | 32 | 2  | seed replication | done — roc_auc 0.6304 |
| 4 | s42_b4_n200  | 4  | 42 | batch ablation (small batch) | done — roc_auc 0.6026 |

## Results — see [COMPARISON.md](COMPARISON.md)

- **Seed spread (batch 32):** 0.6395 / 0.6304 / 0.5658 → mean 0.612, std ≈ 0.033. Seed 1 is the low outlier.
- **Batch ablation (seed 42):** batch 32 → 0.6395 vs batch 4 → 0.6026. Batch 4 overfits val loss but ranks worse → **keep batch 32**.

## What each comparison tells us

- **Seed replication (1 vs 2 vs 3):** is the metric stable across training randomness?
  A tight spread → real signal, not a lucky initialization.
- **Batch ablation (1 vs 4):** does batch size change the result? If roc_auc is stable at
  batch 4 vs 32, we can trust small batches for future fast experiments (and the
  `BatchNorm1d` small-batch concern is disproven).

## Timing

~8 min/epoch at 200 students → ~2 h/run → ~8 h for all 4 (overnight). Epoch count is
tunable (`--epochs`).

## After the runs

All 4 done — compiled in [`COMPARISON.md`](COMPARISON.md). Next: proceed to the full faithful
run (`run_train_val_test.py`, all 1,533 students, batch 32), repeated over ≥3 seeds and
reported as mean ± std (see COMPARISON.md "Conclusion & next step").
