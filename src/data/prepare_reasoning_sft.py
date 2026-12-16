import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from tqdm import tqdm

MODEL_PATH = "models/Qwen3-1.7B"
DATA_PATH = "data/raw/openr1/data/train-00000-of-00010.parquet"
OUTPUT_DIR = Path("data/processed")

MAX_LENGTH = 2048
TRAIN_SIZE = 800
VAL_SIZE = 80
SEED = 42

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

stats = Counter()
samples = {}
pf = pq.ParquetFile(DATA_PATH)

for batch in tqdm(
    pf.iter_batches(batch_size=128),
    total=(pf.metadata.num_rows + 127) // 128
):
    for row in batch.to_pylist():

        problem = (row["problem"] or "").strip()
        answer = (row["answer"] or "").strip()

        if not problem or not answer:
            continue

        candidates = []

        for text, correct, complete in zip(
            row["generations"] or [],
            row["correctness_math_verify"] or [],
            row["is_reasoning_complete"] or []
        ):
            if correct is not True or complete is not True:
                continue

            if not text or "<think>" not in text:
                continue

            if "</think>" not in text:
                continue

            reasoning, final_answer = text.split(
                "</think>", 1
            )

            if not reasoning.replace("<think>", "").strip():
                continue

            if not final_answer.strip():
                continue

            messages = [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": text}
            ]

            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            if "<think>" not in rendered:
                stats["missing_thinking"] += 1
                continue

            if "</think>" not in rendered:
                stats["missing_thinking"] += 1
                continue

            length = len(tokenizer.encode(
                rendered,
                add_special_tokens=False
            ))

            if length > MAX_LENGTH:
                stats["too_long"] += 1
                continue

            candidates.append({
                "uuid": row["uuid"],
                "messages": messages,
                "answer": answer,
                "problem_type": row["problem_type"],
                "source": row["source"],
                "num_tokens": length
            })

        if not candidates:
            continue

        best = min(
            candidates,
            key=lambda x: x["num_tokens"]
        )

        key = re.sub(r"\s+", " ", problem).strip()

        if key in samples:
            stats["duplicates"] += 1

        if (
            key not in samples
            or best["num_tokens"] < samples[key]["num_tokens"]
        ):
            samples[key] = best

samples = list(samples.values())
random.Random(SEED).shuffle(samples)

val_data = samples[:VAL_SIZE]
train_data = samples[VAL_SIZE:VAL_SIZE + TRAIN_SIZE]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for name, data in [
    ("reasoning_sft_train.jsonl", train_data),
    ("reasoning_sft_val.jsonl", val_data)
]:
    path = OUTPUT_DIR / name

    with path.open("w", encoding="utf-8") as f:
        for row in data:
            f.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    print(f"\nSaved: {path}")
    print(f"Samples: {len(data)}")

    if data:
        print("Average tokens:",
              round(sum(x["num_tokens"] for x in data)
                    / len(data)))

    print("Problem types:",
          dict(Counter(x["problem_type"] for x in data)))

print("\nTotal valid problems:", len(samples))
print("Filtering statistics:", dict(stats))
