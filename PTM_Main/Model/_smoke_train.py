"""Smoke test: run the full PTM pipeline on a 100-student slice for 2 steps.

Catches wiring bugs (dict ordering, pack_padded_sequence, OOM, tokenizer/model
construction) before the real dev-slice run. Temp script — not for final numbers.
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # PTM_Main
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import random
import numpy as np
import torch
from helper import *
from Models import *
import torch.nn as nn
from Data.Data import *
from Config import Config
from Data.choosedataset import *
from transformers import AutoTokenizer
import Data.Data_Embedding as Data_Embedding

config = Config()
latents = True

data = Falcon(latents=latents)
df = data.df
Data_Embedding.load(data.embedded)

# slice to 100 students
random.seed(0)
students = list(df["student_id"].unique())
random.shuffle(students)
slice_students = students[:100]
df = df[df["student_id"].isin(slice_students)].reset_index(drop=True)
# re-encode student ids to contiguous 0..N-1 (latent_matrix is Embedding(N, 3))
remap = {old: new for new, old in enumerate(sorted(df["student_id_encoded"].unique()))}
df["student_id_encoded"] = df["student_id_encoded"].map(remap).astype(int)
print(f"smoke slice: {len(df)} rows, {df['student_id'].nunique()} students, "
      f"labels={df['Label'].value_counts().to_dict()}", flush=True)

df["prev_tasks"] = df["prev_tasks"].apply(lambda x: [i[-config.padding_size_code:] for i in x])

text_tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)
if text_tokenizer.pad_token is None:
    text_tokenizer.pad_token = text_tokenizer.eos_token

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, flush=True)

dataset = Data_Embedding.DatasetPTM
model = PTM(config.text_model_name, config.max_len_code, len(np.unique(df["student_id_encoded"])))
caculate_func = caculate_2losses
criterion = [nn.BCEWithLogitsLoss(), nn.L1Loss()]

train_dataloader, valid_dataloader, test_dataloader = create_data_loader(
    df, dataset, text_tokenizer, max_len_code=config.max_len_code,
    padding_size_q=config.number_coding_tasks, padding_size_code=config.padding_size_code,
    batch_size=config.batch_size, create_split=True)
print(f"dataloaders: train={len(train_dataloader)} valid={len(valid_dataloader)} "
      f"test={len(test_dataloader)}", flush=True)

model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=1e-4)

# inspect one batch
batch = next(iter(train_dataloader))
print("batch keys:", list(batch.keys()), flush=True)
for k, v in batch.items():
    print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype}", flush=True)

model.train()
for step, b in enumerate(train_dataloader):
    if step >= 2:
        break
    optimizer.zero_grad()
    loss = caculate_func(b, model, device, criterion)
    loss.backward()
    optimizer.step()
    print(f"step {step}: loss={loss.item():.4f}", flush=True)

print("SMOKE TRAIN OK", flush=True)
