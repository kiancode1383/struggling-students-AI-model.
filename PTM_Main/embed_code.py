"""
Phase 2 — CodeBERT code embeddings (faithful adaptation of CreateDataEmbedding.py).

Reads Datasets/falcon.pkl, embeds every unique code snapshot with the local
codebert-base (identical weights to microsoft/codebert-base) into a 768-dim CLS
vector, and saves Datasets/falcon_to_model_output.pkl as {code: [768 floats]}.

Only change vs. the original: `code_model_name` points at the local folder
(offline, same weights). Batch padding is dynamic instead of max_length — this is
RESULT-IDENTICAL (pad tokens are masked out of attention and appended at the end,
so the CLS embedding is unchanged) but much faster on short code.
"""
import os
import re
import sys
import gc
import time
import pickle
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModel

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))          # PTM_Main/
ROOT = os.path.dirname(HERE)                               # project root
CODE_MODEL_PATH = os.path.join(ROOT, "codebert-base")
DATASETS = os.path.join(HERE, "Datasets")
FALCON_PKL = os.path.join(DATASETS, "falcon.pkl")
EMBED_PKL = os.path.join(DATASETS, "falcon_to_model_output.pkl")
MAX_LEN = 512
BATCH_SIZE = 32


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_all_code(df):
    """Flatten prev_tasks (30 tasks x snapshots) into a set of unique code strings."""
    codes = set()
    for tasks in df["prev_tasks"]:
        for snaps in tasks:
            codes.update(snaps)
    return codes


def embed(codes, model, tokenizer, device, batch_size):
    codes = list(codes)
    emb = {}
    n = len(codes)
    t0 = time.time()
    last_log = t0
    for i in range(0, n, batch_size):
        batch = codes[i:i + batch_size]
        enc = tokenizer(batch, max_length=MAX_LEN, padding=True,
                        truncation=True, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model(input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        out_list = out.tolist()  # one device->host sync per batch
        for j, c in enumerate(batch):
            emb[c] = out_list[j]
        del input_ids, attention_mask, out, out_list
        done = i + len(batch)
        if time.time() - last_log >= 30.0 or done >= n:
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            remaining = (n - done) / rate if rate > 0 else 0.0
            log(f"embedded {done}/{n} snippets "
                f"({elapsed / 60:.1f} min elapsed, {rate:.0f}/s, ~{remaining / 60:.1f} min left)")
            last_log = time.time()
        if (i // batch_size) % 100 == 0:
            gc.collect()
            torch.cuda.empty_cache()
    return emb


def main():
    log("=== Phase 2: CodeBERT code embeddings ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        log(f"device: cuda ({torch.cuda.get_device_name(0)}, "
            f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB)")
    else:
        log("device: cpu")

    log(f"loading tokenizer + model from {CODE_MODEL_PATH} ...")
    tokenizer = AutoTokenizer.from_pretrained(CODE_MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(CODE_MODEL_PATH).to(device)
    model.eval()
    log(f"model hidden_size: {model.config.hidden_size}")

    log(f"reading {FALCON_PKL} ...")
    df = pd.read_pickle(FALCON_PKL)
    all_code = extract_all_code(df)
    log(f"unique code snippets: {len(all_code)}")
    empty = [c for c in all_code if not c.strip()]
    log(f"empty/whitespace snippets (should be 0): {len(empty)}")

    log(f"embedding with batch_size={BATCH_SIZE} ...")
    rows = embed(all_code, model, tokenizer, device, BATCH_SIZE)
    log(f"embedded {len(rows)} snippets")

    log(f"saving {EMBED_PKL} ...")
    with open(EMBED_PKL, "wb") as f:
        pickle.dump(rows, f)
    log(f"done. pickle bytes: {os.path.getsize(EMBED_PKL)}")
    log("=== Phase 2 complete ===")


if __name__ == "__main__":
    main()
