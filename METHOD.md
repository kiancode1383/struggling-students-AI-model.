# Method — PTM (Proficiency Taxonomy Model)

We reproduce the paper's **PTM** from *"Detecting Struggling Student Programmers using Proficiency Taxonomies"* (ECAI 2025) **exactly**. Fidelity to the original is the top priority — same models, hyperparameters, preprocessing, loss, and metrics.

## Architecture

| Component | Role | Trainable? |
|---|---|---|
| **CodeBERT** (`microsoft/codebert-base`, local copy) | embed each code snapshot → 768-dim | ❌ frozen, precomputed |
| **Snapshot LSTM** (`lstm_snapshots`) | a student's attempts on *one task* → one task representation | ✅ |
| **Submission LSTM** (`lstm_submissions`) | ~30 task representations → a **skills vector** (proficiency profile) | ✅ |
| **Text encoder** (`google-bert/bert-base-cased`) | embed the *target task's* prompt (`[CLS]`) | ❌ frozen (`no_grad`) |
| **Latent student embedding** | per-student 3-dim embedding + interaction layer | ✅ |
| **Cross-attention** | skills vector attends over the target-task text | ✅ |
| **Skill-importance gate** | weights skills by the task's required concepts | ✅ |
| **Output MLP** | → single logit → sigmoid → P(struggling) | ✅ |

## Losses (multi-task)

1. **Binary** — `BCEWithLogitsLoss(pred, struggling_label)`.
2. **Skill auxiliary** — `L1Loss(sigmoid(skills_vec), skills_vec_ground_truth)`.
3. **Combined** — `0.5 * binary + 0.5 * skill` (weights from `helper.py`).

The auxiliary skill loss forces the model to *learn the taxonomy* (the student's proficiency across concepts), not just the final label.

## Skill vectors (the Proficiency Taxonomy)

The model represents each student as a **proficiency profile** — the "skill vector" — and predicts
struggling *from* it. There are two skill vectors, and the distinction is the point of the method.

**10 concepts (the taxonomy):** `IfElse, Loops, MathOperations, LogicOperations, StringOperations,
List, FileOperations, Functions, Dictionary, Tuple` (merged from 20 raw Falcon concepts; for Falcon
`LogicOperations` maps to nothing, so that slot is always 0).

### Ground-truth skill vector (computed, not learned)

Built in `choosedataset.py:add_skills_vec` from the student's 30 prior tasks:

```
skills_vec[c] = Σ over 30 tasks of [ task uses concept c ? ] × [ student's final score on that task ]
```

then min-max normalized per dimension (with ≤0 values replaced by the column mean). Each entry
answers: *"how much total score did this student earn on tasks requiring this concept?"* It is a
coarse per-concept "report card" of demonstrated proficiency.

### Learned skill vector (the model's output)

`Models.py` pipeline: CodeBERT (frozen) → snapshot LSTM (within a task) → submission LSTM (across
the ~30 tasks) → `skills_rep` (Linear 512 → 10) → the 10-dim skill vector. The model reconstructs
the profile from raw code history rather than being handed it.

### Latent dimensions (10 → 13)

Ten named concepts don't capture everything about a student, so the model appends **3 learned latent
dims** from a per-student `Embedding(N, 3)` + interaction layer. The 13-dim result (10 known + 3
latent) is the **TBPP** that actually feeds the cross-attention and the skill-importance gate.

### Why the auxiliary loss

The L1 loss ties the learned vector to the ground-truth taxonomy, forcing the model to learn a
*meaningful* intermediate representation (the proficiency profile) before predicting struggling —
not just a black-box label. A side benefit: the learned skill vector is an interpretable artifact
(a per-student "strong at Loops, weak at Functions" profile) alongside the struggling score.

## Fidelity contract

- **Text model:** `google-bert/bert-base-cased` (unchanged, not swapped).
- **Code model:** `microsoft/codebert-base` — the local `codebert-base/` folder is an identical copy (no deviation, and offline).
- **Hyperparameters:** the original `Config.py` values — lr 1e-4, batch 32, max_len_code 768, padding_size_code 100, number_coding_tasks 30, epoch 15, dataset 1.
- **Preprocessing:** faithful port of `Preprocessing_Falcon.py` (same label heuristic, same 30-task window).
- **Metrics:** ROC-AUC + precision/recall/F1 at threshold 0.5 and at the ROC-optimal threshold.

## Offline note

CodeBERT is local → code embedding is offline. `bert-base-cased` is **not cached** → a one-time download is required before training (the only online step). A temporary local-CodeBERT stand-in may be used *only* to smoke-test the pipeline mechanics; it must **never** be used for final numbers.
