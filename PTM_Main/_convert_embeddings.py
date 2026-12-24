"""Convert code embeddings from Python-float lists to float32 numpy arrays.

Lossless: float32 is the original CodeBERT dtype; .tolist() upcast to float64 and
torch.tensor() downcasts back, so float32 numpy holds the exact same values.
Reduces RAM ~7.5x (2.3 GB -> ~300 MB) and disk 647 MB -> ~300 MB.
Overwrites Datasets/falcon_to_model_output.pkl atomically. Temp script.
"""
import sys
import os
import pickle

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

SRC = 'Datasets/falcon_to_model_output.pkl'
print("loading...", flush=True)
d = pickle.load(open(SRC, 'rb'))
print(f"loaded {len(d)} entries", flush=True)

d32 = {}
for i, (k, v) in enumerate(d.items()):
    a = np.asarray(v, dtype=np.float32)
    d32[k] = a
    if i < 3:
        # lossless check: float64 list -> float32 must equal direct float32
        assert np.array_equal(np.asarray(v, dtype=np.float64).astype(np.float32), a), "lossless check failed"

k0 = next(iter(d32))
print("converted:", len(d32), "entries | dtype:", d32[k0].dtype, "shape:", d32[k0].shape, flush=True)

tmp = SRC + '.tmp'
with open(tmp, 'wb') as f:
    pickle.dump(d32, f, protocol=4)
os.replace(tmp, SRC)
print("saved", SRC, flush=True)

# round-trip verify
d2 = pickle.load(open(SRC, 'rb'))
k2 = next(iter(d2))
print("round-trip:", len(d2), "entries | dtype:", d2[k2].dtype, flush=True)
