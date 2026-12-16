import json
import re
from pathlib import Path
from collections import Counter, defaultdict

from audit_datasets import load

THRESHOLD = 0.65


def ngrams(text, n=5):
    text = re.sub(r"\s+", " ", text.lower()).strip()
    if len(text) < n:
        return {text}
    return {
        text[i:i+n]
        for i in range(len(text)-n+1)
    }


def compare(train_path, eval_path):
    train = load(train_path)
    evaluation = load(eval_path)

    train_grams = [ngrams(q) for q in train]
    inverted = defaultdict(list)

    for i, grams in enumerate(train_grams):
        for gram in grams:
            inverted[gram].append(i)

    matches = []

    for question in evaluation:
        grams = ngrams(question)
        counts = Counter()

        for gram in grams:
            counts.update(inverted.get(gram, []))

        for idx, intersection in counts.items():
            union = (
                len(grams)
                + len(train_grams[idx])
                - intersection
            )

            score = intersection / union

            if score >= THRESHOLD:
                matches.append({
                    "train_dataset": train_path.stem,
                    "eval_dataset": eval_path.stem,
                    "similarity": round(score, 6),
                    "train_question": train[idx],
                    "eval_question": question,
                })

    print(
        f"{train_path.stem} vs {eval_path.stem}: "
        f"{len(matches)} candidates"
    )

    return matches


def main():
    processed = Path("data/processed")

    train_paths = [
        processed / "reasoning_sft_train.jsonl",
        processed / "reasoning_grpo_train.parquet",
        processed / "deepscaler_grpo_train.parquet",
    ]

    eval_paths = [
        processed / "reasoning_sft_val.jsonl",
        processed / "reasoning_grpo_val.parquet",
        processed / "deepscaler_grpo_val.parquet",
        Path("data/benchmarks/gsm8k_test.parquet"),
    ]

    matches = []

    for train_path in train_paths:
        for eval_path in eval_paths:
            matches.extend(compare(train_path, eval_path))

    matches.sort(
        key=lambda x: x["similarity"],
        reverse=True,
    )

    output = Path("outputs/data_audit")
    output.mkdir(parents=True, exist_ok=True)

    (output / "near_duplicates.json").write_text(
        json.dumps(matches, indent=2, ensure_ascii=False)
    )

    print(f"\nTotal candidates: {len(matches)}")


if __name__ == "__main__":
    main()
