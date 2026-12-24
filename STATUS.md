# Status — this machine, the environment, and the data

## Hardware (verified live)

| Component | Value | Note |
|---|---|---|
| GPU | NVIDIA **Quadro T1000**, **4 GB** VRAM | Turing `sm_75` (cap 7.5); driver 555.99 / CUDA 12.5 |
| CPU | Intel i7-9850H, 6c/12t | — |
| RAM | 16 GB | — |

> 4 GB VRAM is *enough* for this model (peak ≈ 1 GB). The real limit is **speed** (low TFLOPS), which is why we precompute embeddings and use small batches.

## Python environments (what actually exists)

| Env | Python | torch | transformers | pandas | numpy | sklearn | CUDA | parquet reader |
|---|---|---|---|---|---|---|---|---|
| **`SessionBot/venv-gpu-speaker`** ✅ | 3.12.6 | 2.6.0+cu124 | 5.14.1 | 3.0.5 | 2.5.1 | 1.9.0 | **yes** | ✅ pyarrow 27.0.0 |
| Python 3.14 (default) | 3.14 | 2.15.0+cpu | 5.12.1 | 3.0.3 | 2.4.6 | 1.9.0 | no | ❌ none |
| Python 3.12 (base) | 3.12 | — | ❌ | — | — | — | — | ❌ none |

**The environment we use:**

```
C:\Users\Hi\Desktop\TOOLS, GAMES and others\PythonProject\SessionBot\venv-gpu-speaker\Scripts\python.exe
```

Note: the default `python` in a shell points to a *hermes-agent* venv (3.11.15) and has **no** ML libs — always invoke the path above explicitly.

## Data (what's on disk)

- `Dataset/falcon_code_pilot/data/submitted/` — **30 parquet shards** (`train`/`validation`/`test` × 10).
- **Schema (17 columns):** `id, student_id, course_id, problem_id, timestamp, score, code_hash, source_code, redacted, type, exam, prompt, testcase, max_score, concepts, original_source_code, correct`.
- Splits are by `course_id`: **2 = train, 3 = validation, 4 = test**.
- Everything preprocessing needs is present: `timestamp` (chronological order), `source_code` (cleaned), `score`, `max_score`, `type` (to drop `project`), `prompt`, `concepts`.
- **Not on disk:** the `full` subset, raw CSVs (`falconcode_v1_*.csv`), and `data/raw/FalconCodeCSV.zip`.

## Model weights (fidelity)

- `codebert-base/` — **local** (a copy of `microsoft/codebert-base`, RoBERTa, 768-dim). ✅ Identical weights → no deviation, and offline.
- `bert-base-cased` — **not cached**. Required for fidelity (the original text encoder). → one-time online download before training. A local-CodeBERT stand-in may be used only to smoke-test the pipeline; never for final numbers.

## ✅ RESOLVED — parquet reader

**Decision A taken (2026-12-23):** installed `pyarrow 27.0.0` into `venv-gpu-speaker` and verified it reads the parquet. Blocker cleared. *(Option B — raw CSVs — rejected: 585 MB download + re-implementing the cleaning pipeline.)*

## Verified data facts (read from the parquet)

- **610,425 total rows** in the `submitted` subset: train 220,926 · validation 210,297 · test 179,202.
- `student_id`: anonymized UUID string (e.g. `f729ed17-055e-47c2-...`).
- `timestamp`: string `"2021-04-19 19:49:06"` → `pd.to_datetime` for ordering.
- `concepts`: numpy array of concept names (e.g. `['function_def','function_return','dictionary']`).
- `type`: only **`lab`** and **`skill`** (no `project` — already filtered out in `submitted`).
- `score` int (0..max_score), `max_score` float (e.g. 100.0), `correct` bool = `score == max_score`.
- `course_id`: 2/3/4 = train/val/test (already split by course).

## Phase progress

- **Phase 0 — unblock** ✅ (pyarrow 27.0.0).
- **Phase 1 — preprocess** ✅ (2026-12-23): `PTM_Main/preprocess_falcon.py` → `Datasets/falcon.pkl` (30,529 rows: train 9,707 · val 12,055 · test 8,767; struggling 8,385 / not 22,144) + `Datasets/falcon/cleaned_questions.csv` (569 course–problem pairs → 10 merged concepts). Verified: dims 10/13, both classes non-empty, 0 missing concept keys. Empty `source_code` (1,348 rows) mapped to `score=-1` (the original's "no clean code" sentinel) and dropped.
- **Phase 2 — code embeddings** ✅ DONE (2026-12-23): `embed_code.py` → `Datasets/falcon_to_model_output.pkl` (95,188 entries, 768-dim, 0 non-finite, 647 MiB, ~95 min). Verified: all 95,188 `prev_tasks` code strings have an embedding (0 missing → no `KeyError` at train time). Dynamic vs `max_length` padding diff = 1.5e-5 (float32 noise) — method-identical.
- **Phase 3 pre-checks** ✅ verified (2026-12-23): (1) embedding format matches original — keys = exact `prev_tasks` code strings (same `chain.from_iterable` extraction), values = 768-dim `.tolist()`, filename `Datasets/falcon_to_model_output.pkl`, `max_model_len`=512. (2) `cleaned_questions.csv` = 28 cols (`Unnamed: 0` + `id..max_score` (7 meta) + 20 concept cols) — matches `_prev_constracts`'s `columns[1:]` → `columns[7:]`. (3) 20 raw concept names in CSV == `programing_concepts.json['falcon']` (→ 10 merged, `LogicOperations` empty → always 0). (4) `bert-base-cased` downloaded once (online) — tokenizer `[PAD]`/512, model 768-dim.
- **Phase 3 — smoke test** ✅ (2026-12-23): full PTM pipeline runs end-to-end on a 100-student slice — loss 0.4496→0.4298 over 2 steps, no OOM, all batch shapes correct, dict ordering works. Two bugs fixed (see [DEVIATIONS.md](DEVIATIONS.md)): (1) `Data.py` split — pandas 3.0 pyarrow dtype crashed sklearn `train_test_split`; fixed with `list(...)`/`.reindex()` + added `random_state=42`. (2) dev-slice `student_id_encoded` must be re-encoded 0..N-1 (the latent `Embedding(N,3)` is sized by num students).
- **Phase 3 — dev slice** ✅ ran (2026-12-23): `Model/run_dev_slice.py`, 200 students — loss decreasing (0.3827→0.3643 over 2 epochs, val 0.3566→0.3559, no leakage). ~9 min/epoch (frozen `bert-base-cased` live on 512-padded prompts dominates).
- **Phase 3 — experiment matrix** ✅ DONE (2026-12-24): 4 runs on the fixed 200-student slice — roc_auc 0.6395 (s42,b32) · 0.6304 (s2,b32) · 0.5658 (s1,b32) · 0.6026 (s42,b4). Seed spread ≈ ±0.03 (seed 1 = low outlier); batch 32 beats batch 4 → keep batch 32. See `reports/COMPARISON.md`.
- **RAM fix** ✅ (2026-12-23): code-embedding dict stored as float32 numpy (was Python floats: ~2.3 GB → ~300 MB, lossless). Training process now ~2.5 GB on the 16 GB machine.

## Version-compatibility risks (when we run)

- **transformers 5.x** and **pandas 3.0** are major-version bumps vs. what the repo was written for (`>=4.30`, `>=2.0`). We control the preprocessing rewrite; we'll verify `Data.py` / `choosedataset.py` (`groupby().apply()` returning `pd.Series`) when we run.
- numpy 2.x and sklearn 1.9 → low risk (the APIs used are stable).
