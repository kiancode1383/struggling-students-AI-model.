"""Measure token length of new_task prompts (bert-base-cased) to size the text padding.
Read-only; temp script.
"""
import sys, pickle
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
from transformers import AutoTokenizer

df = pickle.load(open('Datasets/falcon.pkl', 'rb'))
tok = AutoTokenizer.from_pretrained('google-bert/bert-base-cased')

prompts = df['new_task'].astype(str).tolist()
print('n prompts:', len(prompts), flush=True)

lens = []
BS = 256
for i in range(0, len(prompts), BS):
    b = prompts[i:i+BS]
    enc = tok(b, padding=False, truncation=False)['input_ids']
    lens += [len(x) for x in enc]
lens = np.array(lens)
print('max:', lens.max(), '| mean: %.1f' % lens.mean(),
      '| p50: %d | p95: %d | p99: %d | p99.9: %d' % (
          np.percentile(lens, 50), np.percentile(lens, 95),
          np.percentile(lens, 99), np.percentile(lens, 99.9)), flush=True)
for t in [64, 96, 128, 160, 192, 256, 384, 512]:
    print('  > %d tokens: %d (%.2f%%)' % (t, (lens > t).sum(), (lens > t).mean() * 100), flush=True)
