"""Dev-slice training — faithful to run_train_val_test.py, on a small student slice.

Differences from the original (all fidelity-preserving / documented):
  - trains on N_STUDENTS students instead of the full set (speed for correctness checks);
  - re-encodes student_id_encoded to 0..N-1 after slicing (the latent embedding is sized
    by num unique students, so a slice needs contiguous ids);
  - sets fixed seeds (D9) — the original split/training were non-reproducible.
Final numbers still come from run_train_val_test.py on the full data.
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

from helper import *
from Models import *
import torch.nn as nn
from Data.Data import *
from Config import Config
from Data.choosedataset import *
from sklearn.metrics import roc_curve
from transformers import AutoTokenizer
import Data.Data_Embedding as Data_Embedding

N_STUDENTS = 200

config = Config()
latents = True if config.run_model == 'PTM' else False

data = [Codeworkout, Falcon][config.dataset](latents=latents)
df = data.df

Data_Embedding.load(data.embedded)

# --- dev slice ---
students = list(df['student_id'].unique())
random.shuffle(students)
slice_students = students[:N_STUDENTS]
df = df[df['student_id'].isin(slice_students)].reset_index(drop=True)
remap = {old: new for new, old in enumerate(sorted(df['student_id_encoded'].unique()))}
df['student_id_encoded'] = df['student_id_encoded'].map(remap).astype(int)
print(f"dev slice: {len(df)} rows, {df['student_id'].nunique()} students", flush=True)

df['prev_tasks'] = df['prev_tasks'].apply(lambda x: [i[-config.padding_size_code:] for i in x])

print(df['Label'].value_counts(), flush=True)

text_tokenizer = AutoTokenizer.from_pretrained(config.text_model_name)
if text_tokenizer.pad_token is None:
    text_tokenizer.pad_token = text_tokenizer.eos_token

device_name = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device_name)
print(config.run_model, flush=True)

if config.run_model == 'PTM':
    dataset = Data_Embedding.DatasetPTM
    model = PTM(config.text_model_name, config.max_len_code, len(np.unique(df['student_id_encoded'])))
    caculate_func = caculate_2losses
    criterion = [nn.BCEWithLogitsLoss(), nn.L1Loss()]
else:
    dataset = Data_Embedding.DatasetOneLoss
    model = AblationStudy(config.padding_size_code, config.text_model_name, config.max_len_code)
    caculate_func = caculate_1loss
    criterion = nn.BCEWithLogitsLoss()

train_dataloader, valid_dataloader, test_dataloader = create_data_loader(
    df, dataset, text_tokenizer, max_len_code=config.max_len_code,
    padding_size_q=config.number_coding_tasks, padding_size_code=config.padding_size_code,
    batch_size=config.batch_size, create_split=True)

print(len(train_dataloader), len(valid_dataloader), len(test_dataloader), flush=True)
print(train_dataloader.dataset.df['Label'].value_counts())
print(valid_dataloader.dataset.df['Label'].value_counts())
print(test_dataloader.dataset.df['Label'].value_counts())
print(len(set(train_dataloader.dataset.df['student_id'])),
      len(set(valid_dataloader.dataset.df['student_id'])),
      len(set(test_dataloader.dataset.df['student_id'])))
print("train∩valid:", set(train_dataloader.dataset.df['student_id']).intersection(set(valid_dataloader.dataset.df['student_id'])))
print("train∩test:", set(train_dataloader.dataset.df['student_id']).intersection(set(test_dataloader.dataset.df['student_id'])))
print("valid∩test:", set(valid_dataloader.dataset.df['student_id']).intersection(set(test_dataloader.dataset.df['student_id'])))

optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=1e-4)
model = model.to(device)

model = training_loop(model=model, train_dataloader=train_dataloader, test_dataloader=valid_dataloader,
                      optimizer=optimizer, criterion=criterion, device=device,
                      name='PTM_dev_slice.pth', caculate_func=caculate_func)

all_labels, all_probs = eval_loop(model, valid_dataloader, device, caculate_func=caculate_func)
fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
best_threshold = thresholds[(tpr - fpr).argmax()]

y_labels, y_probs = eval_loop(model, test_dataloader, device, caculate_func=caculate_func)
results(0.5, y_labels, y_probs)
results(best_threshold, y_labels, y_probs)
