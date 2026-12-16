import json
import random
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

SEED = 42
MAX_PROMPT_LENGTH = 512

RAW_PATH = Path("data/raw/deepscaler/deepscaler.json")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(
    "models/Qwen3-1.7B",
    local_files_only=True
)

with RAW_PATH.open() as f:
    data = json.load(f)

records = []
seen = set()
invalid = 0
too_long = 0
duplicates = 0

for index, row in enumerate(data):

    problem = str(row.get("problem") or "").strip()
    answer = str(row.get("answer") or "").strip()

    if not problem or not answer:
        invalid += 1
        continue

    if problem in seen:
        duplicates += 1
        continue

    prompt = problem + (
        "\nSolve the problem step by step. "
        "Put your final answer in \\boxed{}."
    )

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True
    )

    if len(tokens) > MAX_PROMPT_LENGTH:
        too_long += 1
        continue

    seen.add(problem)

    records.append({
        "data_source": "deepscaler",
        "prompt": messages,
        "ability": "math",
        "reward_model": {
            "style": "rule",
            "ground_truth": answer
        },
        "extra_info": {
            "index": index,
            "question": problem,
            "solution": str(row.get("solution") or ""),
            "prompt_tokens": len(tokens)
        }
    })

rng = random.Random(SEED)
rng.shuffle(records)

assert len(records) >= 600

train = records[:500]
val = records[500:600]
debug = train[:16]

splits = {
    "train": train,
    "val": val,
    "debug": debug
}

for split, samples in splits.items():

    path = OUTPUT_DIR / f"deepscaler_grpo_{split}.parquet"

    pd.DataFrame(samples).to_parquet(
        path,
        index=False
    )

    print(f"Saved {path}: {len(samples)} samples")

print("\n===== Dataset Statistics =====")
print("Raw Samples:", len(data))
print("Invalid Samples:", invalid)
print("Duplicate Samples:", duplicates)
print("Too Long:", too_long)
print("Valid Samples:", len(records))

print("\nDeepScaleR Preparation Completed")
