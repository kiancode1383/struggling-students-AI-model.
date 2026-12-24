# Plan

> **Fidelity is the top priority.** This is university research — we reproduce the original ECAI-2025 PTM paper *exactly* (models, hyperparameters, preprocessing, loss, metrics). See [METHOD.md](METHOD.md).

## Goal

Train a model that classifies **struggling vs. not-struggling** for a student on a target programming task, using their complete prior coding history — matching the original paper's method and results.

## Strategy (fidelity-first, hardware-aware)

- The trainable network is tiny; the encoders are **frozen** (CodeBERT for code, `bert-base-cased` for prompts).
- **Code embeddings are precomputed** (as the original design does). The **text encoder runs live but frozen** (`no_grad`), exactly as in the original code.
- Keep the **original hyperparameters** (batch 32, padding 100, …). The dev slice (few hundred students) keeps iteration fast without touching them.
- **Short iterations**: dev-slice first, one knob at a time, readable logs.

## Locked decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | Dataset = **FalconCode** only | It's the only dataset with data on disk (Codeworkout raw files are absent). |
| D2 | **Text = `google-bert/bert-base-cased`** (original); **code = local `codebert-base`** | Fidelity. Local CodeBERT is the identical model, so no deviation; bert-base-cased needs one online download (the only online step). |
| D3 | Run in **`SessionBot/venv-gpu-speaker`** | Only environment with torch built for CUDA. |
| D4 | **Original hyperparameters** (batch 32, lr 1e-4, …) | Fidelity. Dev slice is small enough to stay fast; use gradient accumulation only if OOM (keeps effective batch 32). |
| D5 | User runs commands in **cmd**; logs via `tee` | Faster turnaround; user reads logs, brings them back. |
| D6 | **train/val/test split** first, k-fold later | Single split iterates faster; k-fold only for final numbers. |
| D7 | **Precompute code embeddings only** (text runs live, frozen) | Matches the original code path exactly. |
| D8 | **Dev slice** (~200 students) before full data | Correctness before scale. |
| D9 | **Reproducibility**: fixed seed + saved split IDs | Accurate, comparable runs. |
| D10 | **Reproduce the paper exactly** | Fidelity to original docs (models, hyperparams, preprocessing, loss, metrics). |

## Phases

- **Phase 0 — Unblock.** ✅ DONE (2026-12-23) — `pyarrow 27.0.0` installed & verified; parquet reads cleanly (610k rows).
- **Phase 1 — Preprocess.** ✅ DONE (2026-12-23). `PTM_Main/preprocess_falcon.py` → `Datasets/falcon.pkl` (30,529 rows: train 9,707 · val 12,055 · test 8,767; struggling 8,385 / not 22,144) + reconstructed `Datasets/falcon/cleaned_questions.csv` (569 course–problem pairs → 10 merged concepts). Faithful port verified: dims 10/13, both classes non-empty, 0 missing concept keys.
- **Phase 2 — Embed.** ✅ DONE (2026-12-23) — Local CodeBERT → `Datasets/falcon_to_model_output.pkl` (95,188 unique snippets, 768-dim, all covered, 647 MiB).
- **Phase 3 — Solid test-runs.** ✅ DONE (2026-12-24) — smoke test ✅, dev slice ✅, 4-run experiment matrix ✅. roc_auc ≈ 0.63 ± 0.03 on the 200-student slice; batch 32 beats batch 4; all runs ≫ 0.5, no leakage. See `reports/COMPARISON.md`.
- **Phase 4 — Full model.** ⏳ next (awaiting decision) — scale to all ~1,533 students, batch 32, ≥1 seed (recommend ≥3 for mean±std); then optionally k-fold and baselines.

## Config (fidelity — keep original values)

- `PTM_Main/Config.py`: **unchanged** — `text_model_name = 'google-bert/bert-base-cased'`, lr 1e-4, batch 32, max_len_code 768, padding_size_code 100, number_coding_tasks 30, epoch 15, dataset 1.
- `PTM_Main/Preprocessing/Config.py`: `code_model_name` → local `codebert-base` path (identical weights to `microsoft/codebert-base`).
- Create the missing `Datasets/` folder (the code reads `.pkl` from `Datasets/`).
- `bert-base-cased` will be **downloaded once (online)** before training — the only online step, required for fidelity.

## What "solid and accurate" means — gates

Each gate must pass before advancing:

- **G1 — Clean run:** no runtime errors, dims align, no `KeyError` on the code→embedding lookup.
- **G2 — Overfit sanity:** on a tiny batch, loss drops toward 0 (proves the wiring is correct).
- **G3 — Label sanity:** struggling is a *minority* class, and both classes are non-empty.
- **G4 — No leakage:** zero student overlap across train/val/test.
- **G5 — Reproducible:** same seed → same split and same result.
- **G6 — Honest metrics:** report `roc_auc` + precision/recall/f1 at **both** 0.5 and best-threshold; never accuracy alone.
- **G7 — Fidelity:** config and models match the original docs (no swapped models, no changed hyperparams).

## Success gate → proceed to the full model

Phase 3 (dev slice) must yield **`roc_auc` clearly > 0.5** with no leakage, and the pipeline must run **end-to-end reproducibly**. Only then do we scale to Phase 4.
