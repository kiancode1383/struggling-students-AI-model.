# Deviations from the original PTM code

> Every change from the ECAI-2025 repo, with the reason. The goal is faithful
> reproduction; changes are only for (a) hardware/version compatibility or
> (b) reproducibility — never a different method.

## Code changes

| File | Change | Why | Effect |
|---|---|---|---|
| `Data/Data.py` (`create_data_loader` + k-fold) | `student_id.unique()` → `list(...)`; `id_to_struggle[student_id]` → `.reindex(...).to_numpy()`; added `random_state=42` | pandas 3.0 returns pyarrow-backed strings that sklearn's `train_test_split` can't index (crash); the original split was unseeded (non-reproducible) | None for the method; makes the split reproducible |
| `embed_code.py` (Phase 2) | dynamic padding instead of `max_length`; `code_model_name` → local `codebert-base` | dynamic padding is ~2× faster on the 4 GB GPU; local CodeBERT is the identical model and avoids a download | CLS embeddings differ ≤ 1.5e-5 (float32 noise) — method-identical |
| `Model/run_dev_slice.py` (new, dev-only) | slice + re-encode student ids + fixed seed | correctness testing before full scale | dev-only; final numbers come from `run_train_val_test.py` |
| `Datasets/falcon_to_model_output.pkl` (storage) | Python float lists → `np.float32` arrays | 95,188-entry dict as Python floats ≈ 2.3 GB RAM; float32 numpy ≈ 300 MB | **lossless** (float32 is the original CodeBERT dtype; `.tolist()` upcast to float64, `torch.tensor()` downcasts back) |
| `Model/run_experiment.py` (new, diagnostic) | fixed-epoch loop + per-run reports (vs original early stopping) | apples-to-apples batch/seed comparison; early stopping makes curves hard to compare | diagnostic only; final numbers from `run_train_val_test.py` |

## Not changed (verified faithful)

- `Model/Models.py` — PTM architecture untouched.
- `Model/helper.py` — loss (`caculate_2losses` = 0.5·BCE + 0.5·L1), training/eval loop untouched (per-epoch logging + early-stopping patience 5 preserved).
- `Config.py` — untouched (`text_model_name='google-bert/bert-base-cased'`, lr 1e-4, batch 32, max_len_code 768, padding_size_code 100, number_coding_tasks 30).
- `Preprocessing/Config.py` — `max_model_len=512`; only `code_model_name` → local path.
- `programing_concepts.json` — untouched.

## Notes

- `Config.epoch = 15` is **dead code**: `training_loop` hardcodes `range(100)` with early stopping (patience 5). We reproduce the code's actual behavior (early stopping), not the unused config value.
- `Config.max_len_code = 768` is the **embedding dimension** (CodeBERT/BERT hidden size), not a token length — it must match the 768-dim embeddings.
- **RAM:** this machine has 16 GB. The training process peaked at ~5 GB (mostly the code-embedding dict as Python floats); after the float32 conversion it is ~2.5 GB. Keep other memory-heavy apps closed during full runs.
