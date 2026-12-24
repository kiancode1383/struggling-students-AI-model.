# Commands (run in `cmd`)

First, in a `cmd` window, go here (everything runs from `PTM_Main`):

```bat
cd /d "C:\Users\Hi\Desktop\TOOLS, GAMES and others\PythonProject\کارای بقیه\پروژه_مهندس_حری\PTM_Main"
```

## The Python to use (always)

```bat
set PY="C:\Users\Hi\Desktop\TOOLS, GAMES and others\PythonProject\SessionBot\venv-gpu-speaker\Scripts\python.exe"
```

(`set PY=...` needs to be run once per cmd window.)

## Logging convention

Every run ends with `2>&1 | tee logs\<name>.log` so output shows **live** *and* is **saved** to a file you can read and bring back. `tee` is on PATH (Git). Create the folder once:

```bat
mkdir logs
```

## Phase 0 — unblock ✅ DONE

`pyarrow 27.0.0` installed in the GPU env and verified (parquet reads cleanly).

## Phase 1 — preprocess (parquet → `Datasets/falcon.pkl`) ✅ script ready

```bat
cd /d "C:\Users\Hi\Desktop\TOOLS, GAMES and others\PythonProject\کارای بقیه\پروژه_مهندس_حری\PTM_Main"
mkdir logs
"%PY%" preprocess_falcon.py 2>&1 | tee logs\phase1_preprocess.log
```

Writes:
- `Datasets\falcon\cleaned_questions.csv` (reconstructed concept table)
- `Datasets\falcon.pkl` (the preprocessed frame)

CPU only; ~3–8 min. The last lines print the final row count and **label value counts** — bring those back.

## Phase 2 — code embeddings (local CodeBERT, GPU) ✅ DONE

```bat
cd /d "C:\Users\Hi\Desktop\TOOLS, GAMES and others\PythonProject\کارای بقیه\پروژه_مهندس_حری\PTM_Main"
"%PY%" embed_code.py 2>&1 | tee logs\phase2_embed.log
```

Writes `Datasets\falcon_to_model_output.pkl` = `{code: [768 floats]}` for **95,188** unique snippets.

GPU, batch 32, dynamic padding (~60 min). Dynamic padding is method-identical to the original's `max_length` (pad tokens are masked out of attention → same CLS embedding, measured diff 1.5e-5 = float32 noise) and ~2× faster. **Keep batch ≤ 32 on this 4 GB GPU — larger batches thrash and get *slower*** (batch 128 measured ~4× slower than batch 32).

## Phase 3 — train / val / test (dev slice first)

```bat
cd /d "C:\Users\Hi\Desktop\TOOLS, GAMES and others\PythonProject\کارای بقیه\پروژه_مهندس_حری\PTM_Main"
"%PY%" Model\run_train_val_test.py 2>&1 | tee logs\run_train.log
```

## Phase 4 — full model / k-fold (later)

```bat
cd /d "C:\Users\Hi\Desktop\TOOLS, GAMES and others\PythonProject\کارای بقیه\پروژه_مهندس_حری\PTM_Main"
"%PY%" Model\run_k_fold.py 2>&1 | tee logs\run_kfold.log
```

> The shape is always `cd /d ...\PTM_Main` then `"%PY%" <script.py> 2>&1 | tee logs\<name>.log`.
