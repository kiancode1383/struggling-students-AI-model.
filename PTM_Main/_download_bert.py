"""One-time online download of the text encoder (google-bert/bert-base-cased).

Required for fidelity (the original text_model_name). Downloads tokenizer + model
to the HuggingFace cache; subsequent runs use the cache (offline again).
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from transformers import AutoTokenizer, AutoModel

print("downloading tokenizer ...", flush=True)
t = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
print(f"tokenizer ok | pad_token={t.pad_token} | model_max_length={t.model_max_length}", flush=True)

print("downloading model ...", flush=True)
m = AutoModel.from_pretrained("google-bert/bert-base-cased")
print(f"model ok | hidden_size={m.config.hidden_size}", flush=True)
print("DOWNLOAD DONE", flush=True)
