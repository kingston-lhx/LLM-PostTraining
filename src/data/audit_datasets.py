import json
import re
import unicodedata
from pathlib import Path
from collections import Counter
from itertools import combinations

import pandas as pd


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_question(row):
    extra = row.get("extra_info")

    if isinstance(extra, dict) and extra.get("question"):
        return extra["question"]

    for key in ("question", "problem"):
        if isinstance(row.get(key), str):
            return row[key]

    for key in ("messages", "prompt", "conversations"):
        messages = row.get(key)

        if hasattr(messages, "tolist"):
            messages = messages.tolist()

        if isinstance(messages, list):
            for msg in messages:
                role = msg.get("role", msg.get("from"))
                if role in ("user", "human"):
                    return msg.get("content", msg.get("value"))

    raise ValueError(
        f"Unknown dataset schema: {list(row.keys())}"
    )


def clean_question(question):
    suffix = (
        "\nSolve the problem step by step. "
        "Put your final answer in \\boxed{}."
    )

    return normalize(question.removesuffix(suffix))


def load(path):
    if path.suffix == ".parquet":
        rows = pd.read_parquet(path).to_dict("records")
    else:
        rows = [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]

    questions = [
        clean_question(extract_question(row))
        for row in rows
    ]

    assert all(questions), f"Empty question: {path}"

    return questions


def main():
    paths = sorted(
        list(Path("data/processed").glob("*.parquet"))
        + list(Path("data/processed").glob("*.jsonl"))
        + list(Path("data/benchmarks").glob("*.parquet"))
    )

    datasets = {}
    overlaps = []

    print("===== Dataset Statistics =====")

    for path in paths:
        questions = load(path)
        counts = Counter(questions)
        datasets[path.stem] = set(questions)

        print(
            f"{path.stem}: "
            f"total={len(questions)}, "
            f"unique={len(counts)}, "
            f"duplicates={len(questions)-len(counts)}"
        )

    print("\n===== Cross-dataset Overlap =====")

    for a, b in combinations(datasets, 2):
        common = datasets[a] & datasets[b]

        print(f"{a} vs {b}: {len(common)}")

        if common:
            overlaps.append({
                "dataset_a": a,
                "dataset_b": b,
                "overlap_count": len(common),
                "questions": sorted(common),
            })

    output = Path("outputs/data_audit")
    output.mkdir(parents=True, exist_ok=True)

    (output / "exact_overlaps.json").write_text(
        json.dumps(overlaps, indent=2, ensure_ascii=False)
    )

    print("\nAudit completed.")


if __name__ == "__main__":
    main()
