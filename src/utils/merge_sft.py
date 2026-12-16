from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)
from peft import PeftModel

BASE = "models/Qwen3-1.7B"
ADAPTER = "checkpoints/reasoning_sft/final"
OUTPUT = Path("models/Qwen3-1.7B-SFT")

assert not OUTPUT.exists(), f"Output already exists: {OUTPUT}"

tokenizer = AutoTokenizer.from_pretrained(
    BASE,
    local_files_only=True
)

base = AutoModelForCausalLM.from_pretrained(
    BASE,
    dtype=torch.float32,
    low_cpu_mem_usage=True,
    local_files_only=True
)

model = PeftModel.from_pretrained(
    base,
    ADAPTER
)

print("Merging LoRA weights...")

merged = model.merge_and_unload(
    safe_merge=True
)

merged = merged.to(torch.bfloat16)

merged.config.use_cache = True

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

merged.config.pad_token_id = tokenizer.pad_token_id
merged.generation_config.pad_token_id = tokenizer.pad_token_id

merged.save_pretrained(
    OUTPUT,
    safe_serialization=True,
    max_shard_size="2GB"
)

tokenizer.save_pretrained(OUTPUT)

print("Parameters:", sum(
    p.numel() for p in merged.parameters()
))

print("Saved:", OUTPUT)
print("SFT Merge Completed")
