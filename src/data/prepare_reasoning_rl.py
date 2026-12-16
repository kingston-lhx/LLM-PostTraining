import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/gsm8k/main")
OUTPUT_DIR = Path("data/processed")
BENCHMARK_DIR = Path("data/benchmarks")

SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)


def extract_answer(text):
    if "####" not in text:
        raise ValueError(f"Invalid GSM8K answer: {text}")

    answer = text.rsplit("####", 1)[-1].strip()
    answer = answer.replace(",", "")

    if not re.fullmatch(r"-?\d+(?:\.\d+)?", answer):
        raise ValueError(f"Invalid numeric answer: {answer}")

    return answer


def convert(row, split, index):
    question = row["question"].strip()
    answer = extract_answer(row["answer"])

    prompt = question + (
        "\nSolve the problem step by step. "
        "Put your final answer in \\boxed{}."
    )

    return {
        "data_source": "gsm8k",
        "prompt": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "ability": "math",
        "reward_model": {
            "style": "rule",
            "ground_truth": answer
        },
        "extra_info": {
            "split": split,
            "index": index,
            "question": question,
            "solution": row["answer"]
        }
    }


def save(df, split, path):
    records = [
        convert(row, split, int(index))
        for index, row in df.iterrows()
    ]

    pd.DataFrame(records).to_parquet(
        path,
        index=False
    )

    print(f"Saved {path}: {len(records)} samples")


train = pd.read_parquet(
    RAW_DIR / "train-00000-of-00001.parquet"
)

test = pd.read_parquet(
    RAW_DIR / "test-00000-of-00001.parquet"
)

assert len(train) == 7473
assert len(test) == 1319

train = train.drop_duplicates(subset=["question"])
test = test.drop_duplicates(subset=["question"])

train = train.sample(
    frac=1,
    random_state=SEED
)

train_subset = train.iloc[:500]
val_subset = train.iloc[500:600]
debug_subset = train_subset.iloc[:16]

test_subset = test.sample(
    n=200,
    random_state=SEED
)

assert not (
    set(train_subset["question"])
    & set(val_subset["question"])
)

assert not (
    set(train_subset["question"])
    & set(test_subset["question"])
)

assert not (
    set(val_subset["question"])
    & set(test_subset["question"])
)

save(
    train_subset,
    "train",
    OUTPUT_DIR / "reasoning_grpo_train.parquet"
)

save(
    val_subset,
    "validation",
    OUTPUT_DIR / "reasoning_grpo_val.parquet"
)

save(
    debug_subset,
    "debug",
    OUTPUT_DIR / "reasoning_grpo_debug.parquet"
)

save(
    test_subset,
    "test",
    BENCHMARK_DIR / "gsm8k_test.parquet"
)

print("\nGRPO Dataset Preparation Completed")
