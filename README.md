# Detecting Struggling Student Programmers — Working Notes

**Goal:** train a model that, given a student's full coding history plus a target programming task, predicts whether that student **is struggling** on the task.

**Fidelity:** this is university research — we reproduce the original ECAI-2025 paper **exactly** (see [METHOD.md](METHOD.md)).

This repository is the official implementation of *"Detecting Struggling Student Programmers using Proficiency Taxonomies"* (ECAI 2025) — the **PTM (Proficiency Taxonomy Model)**. It embeds code with CodeBERT, models a student's history with a two-level LSTM, and combines the target task's required concepts with the student's latent skills via cross-attention to output a binary "struggling" prediction.

These notes are **ours** (not the paper's). They capture the machine, the data, the method, the plan, and the runbook for *our* effort.

## Index

| Doc | What it is |
|---|---|
| [METHOD.md](METHOD.md) | The PTM architecture and the fidelity contract (how we reproduce the paper). |
| [PLAN.md](PLAN.md) | Roadmap, locked decisions, and success criteria (the "future"). |
| [STATUS.md](STATUS.md) | This machine: hardware, environments, data, and the one blocker (the "now"). |
| [COMMANDS.md](COMMANDS.md) | Exact `cmd` commands to run each phase, with logging convention. |

## TL;DR — where we stand

- **Environment:** use `SessionBot/venv-gpu-speaker` (Python 3.12, torch 2.6 **+CUDA**). GPU = Quadro T1000 (4 GB).
- **Data:** FalconCode `submitted` parquet is local and **complete** (610k rows, 17 columns incl. `timestamp`, `source_code`, `concepts`).
- **Weights (fidelity):** CodeBERT is local (identical to `microsoft/codebert-base`). `bert-base-cased` (the original text encoder) will be downloaded once before training — the only online step.
- **Blocker resolved:** `pyarrow 27.0.0` installed in the GPU env and verified reading the parquet. See [STATUS.md](STATUS.md).
