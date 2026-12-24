"""Diagnostic experiment harness for the PTM model.

Runs the faithful PTM pipeline on a FIXED student slice, varying seed / batch size /
epoch count, and writes a per-run report (per-epoch loss + final metrics) to reports/.

Why this exists (documented deviation): the original `training_loop` runs `range(100)`
with early stopping (patience 5), which makes loss curves across runs hard to compare.
For diagnostics we run a FIXED number of epochs (--epochs) and log every epoch, so the
"compare several runs" workflow is apples-to-apples. Final numbers still come from
run_train_val_test.py (faithful).

The student slice is fixed (SLICE_SEED = 42, identical to run_dev_slice.py), so all runs
share the exact same train/val/test rows; --seed only changes model init + batch order.

Usage:
  python Model/run_experiment.py --n_students 200 --seed 1 --batch_size 32 --epochs 20
"""
import os
import sys
import copy
import json
import argparse
import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import random
import numpy as np
import torch
import torch.nn as nn
from helper import *
from Models import *
from Data.Data import *
from Config import Config
from Data.choosedataset import *
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoTokenizer
import Data.Data_Embedding as Data_Embedding

SLICE_SEED = 42  # fixed slice across every run (matches run_dev_slice.py)


def training_loop_fixed(model, train_dl, valid_dl, optimizer, criterion, device, name, epochs, caculate_func):
    """Train for exactly `epochs` epochs (no early stopping); return best weights + loss history."""
    best_loss = float('inf')
    best_weights = None
    history = []
    for epoch in range(epochs):
        print(f"Epoch: {epoch}", flush=True)
        tl = train_loop(model, train_dl, device, optimizer, criterion, caculate_func)
        vl = eval_loop(model, valid_dl, device, criterion=criterion, caculate_func=caculate_func)
        train_loss = tl / len(train_dl)
        val_loss = vl / len(valid_dl)
        history.append({"epoch": epoch + 1, "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6)})
        print(f"Epoch [{epoch + 1}/{epochs}], Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
    torch.save(best_weights, name)
    model.load_state_dict(best_weights)
    return model, history


def compute_metrics(y_true, y_prob, threshold):
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob > threshold).astype(int)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def write_markdown(report, path):
    cfg = report["config"]
    sp = report["split"]
    lines = [
        f"# Run {report['name']}",
        "",
        f"- timestamp: {report['timestamp']}",
        f"- config: batch {cfg['batch_size']} · lr {cfg['lr']} · seed {cfg['seed']} · "
        f"epochs {cfg['epochs']} · n_students {cfg['n_students']} · slice_seed {cfg['slice_seed']}",
        f"- text model: {cfg['text_model']}",
        f"- split: train {sp['train']} / valid {sp['valid']} / test {sp['test']} students "
        f"({sp['train_rows']} train rows) · no leakage: {sp['no_leakage']}",
        "",
        "## Loss per epoch",
        "",
        "| epoch | train_loss | val_loss |",
        "|-------|-----------|----------|",
    ]
    for h in report["history"]:
        lines.append(f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_loss']:.4f} |")
    lines += [
        "",
        f"best epoch (min val loss): {report['best_epoch']}",
        "",
        "## Test metrics",
        "",
        "| threshold | roc_auc | accuracy | precision | recall | f1 |",
        "|-----------|---------|----------|-----------|--------|----|",
    ]
    for label, m in report["metrics"].items():
        lines.append(
            f"| {label} | {m['roc_auc']:.4f} | {m['accuracy']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} |"
        )
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_students", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--name", type=str, default=None)
    args = ap.parse_args()
    name = args.name or f"s{args.seed}_b{args.batch_size}_n{args.n_students}"

    config = Config()
    latents = config.run_model == 'PTM'
    data = [Codeworkout, Falcon][config.dataset](latents=latents)
    df = data.df
    Data_Embedding.load(data.embedded)

    # --- fixed slice (deterministic across runs) ---
    random.seed(SLICE_SEED)
    students = list(df['student_id'].unique())
    random.shuffle(students)
    slice_students = students[:args.n_students]
    df = df[df['student_id'].isin(slice_students)].reset_index(drop=True)
    remap = {old: new for new, old in enumerate(sorted(df['student_id_encoded'].unique()))}
    df['student_id_encoded'] = df['student_id_encoded'].map(remap).astype(int)

    # --- training randomness (varies with --seed) ---
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    df['prev_tasks'] = df['prev_tasks'].apply(lambda x: [i[-config.padding_size_code:] for i in x])

    text_tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)
    if text_tokenizer.pad_token is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Data_Embedding.DatasetPTM
    model = PTM(config.text_model_name, config.max_len_code, len(np.unique(df['student_id_encoded'])))
    caculate_func = caculate_2losses
    criterion = [nn.BCEWithLogitsLoss(), nn.L1Loss()]

    train_dl, valid_dl, test_dl = create_data_loader(
        df, dataset, text_tokenizer, max_len_code=config.max_len_code,
        padding_size_q=config.number_coding_tasks, padding_size_code=config.padding_size_code,
        batch_size=args.batch_size, create_split=True)

    train_students = set(train_dl.dataset.df['student_id'])
    valid_students = set(valid_dl.dataset.df['student_id'])
    test_students = set(test_dl.dataset.df['student_id'])
    no_leakage = (not (train_students & valid_students)
                  and not (train_students & test_students)
                  and not (valid_students & test_students))

    print(f"[{name}] rows={len(df)} students={df['student_id'].nunique()} "
          f"batches={len(train_dl)}/{len(valid_dl)}/{len(test_dl)} leakage={not no_leakage}",
          flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=1e-4)
    model = model.to(device)

    model, history = training_loop_fixed(model, train_dl, valid_dl, optimizer, criterion, device,
                                         f"PTM_exp_{name}.pth", args.epochs, caculate_func)

    # best threshold from validation
    y_valid, p_valid = eval_loop(model, valid_dl, device, caculate_func=caculate_func)
    fpr, tpr, thrs = roc_curve(np.asarray(y_valid).ravel(), np.asarray(p_valid).ravel())
    best_threshold = float(thrs[(tpr - fpr).argmax()])

    y_test, p_test = eval_loop(model, test_dl, device, caculate_func=caculate_func)
    metrics = {
        "0.5": compute_metrics(y_test, p_test, 0.5),
        "best_threshold": compute_metrics(y_test, p_test, best_threshold),
    }
    print("METRICS", json.dumps(metrics), flush=True)

    report = {
        "name": name,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": {
            "n_students": args.n_students, "seed": args.seed, "batch_size": args.batch_size,
            "epochs": args.epochs, "lr": config.lr, "slice_seed": SLICE_SEED,
            "text_model": config.text_model_name, "run_model": config.run_model,
        },
        "split": {
            "train": len(train_students), "valid": len(valid_students), "test": len(test_students),
            "train_rows": len(train_dl.dataset.df), "no_leakage": no_leakage,
        },
        "history": history,
        "best_epoch": min(range(len(history)), key=lambda i: history[i]["val_loss"]) + 1,
        "metrics": metrics,
    }

    os.makedirs("reports", exist_ok=True)
    with open(f"reports/{name}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    write_markdown(report, f"reports/{name}.md")
    print(f"WROTE reports/{name}.json + reports/{name}.md", flush=True)


if __name__ == "__main__":
    main()
