from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from tqdm import tqdm

PATH = "data/raw/openr1/data/train-00000-of-00010.parquet"

tokenizer = AutoTokenizer.from_pretrained(
    "models/Qwen3-1.7B",
    local_files_only=True
)

pf = pq.ParquetFile(PATH)

stats = Counter()
types = Counter()
lengths = []

for batch in tqdm(
    pf.iter_batches(batch_size=128),
    total=(pf.metadata.num_rows + 127) // 128
):
    for row in batch.to_pylist():

        stats["total_problems"] += 1

        generations = row["generations"] or []
        correctness = row["correctness_math_verify"] or []
        completeness = row["is_reasoning_complete"] or []

        candidates = []

        for text, correct, complete in zip(
            generations, correctness, completeness
        ):
            stats["total_trajectories"] += 1

            if correct is not True:
                continue

            stats["correct_trajectories"] += 1

            if complete is not True or not text:
                continue

            if "</think>" not in text:
                continue

            if not text.split("</think>", 1)[1].strip():
                continue

            messages = [
                {
                    "role": "user",
                    "content": row["problem"]
                },
                {
                    "role": "assistant",
                    "content": text
                }
            ]

            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            length = len(tokenizer.encode(
                rendered,
                add_special_tokens=False,
                truncation=False
            ))

            stats["valid_trajectories"] += 1
            candidates.append(length)

        if candidates:
            stats["valid_problems"] += 1

            # 每道题保留最短的有效推理轨迹
            lengths.append(min(candidates))
            types[row["problem_type"]] += 1

print("\n===== Dataset Statistics =====")

for key, value in stats.items():
    print(f"{key}: {value}")

if lengths:
    print("\n===== Token Length =====")

    for p in [0, 25, 50, 75, 90, 95, 100]:
        print(f"P{p}: {np.percentile(lengths, p):.0f}")

    print("\n===== Available Samples =====")

    for limit in [512, 1024, 2048, 4096, 8192]:
        count = sum(x <= limit for x in lengths)
        print(f"Tokens <= {limit}: {count}")

print("\n===== Problem Types =====")

for key, value in types.most_common():
    print(f"{key}: {value}")
