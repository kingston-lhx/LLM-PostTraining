import json
import re
from decimal import Decimal
from pathlib import Path

import pandas as pd


def gsm8k_accuracy(record):
    boxed = record.get("boxed")
    gold = str(record["ground_truth"]).strip()

    if boxed is None:
        return 0.0

    boxed = boxed.strip().replace(",", "")
    gold = gold.replace(",", "")

    match = re.fullmatch(
        r"([+-]?\d+(?:\.\d+)?)\s*\\?%",
        boxed,
    )

    if match and re.fullmatch(
        r"[+-]?\d+(?:\.\d+)?", gold
    ):
        return float(
            Decimal(match.group(1)) == Decimal(gold)
        )

    return float(record["accuracy"])


def main():
    rows = []

    for path in sorted(
        Path("outputs/evaluation").glob("*_*.jsonl")
    ):
        records = [
            json.loads(line)
            for line in path.read_text().splitlines()
        ]

        if not records:
            continue

        n = len(records)

        rows.append({
            "model": path.stem,
            "samples": n,
            "strict_accuracy": sum(
                r["accuracy"] for r in records
            ) / n,
            "gsm8k_numeric_accuracy": sum(
                gsm8k_accuracy(r) for r in records
            ) / n,
            "legacy_accuracy": sum(
                r["legacy_accuracy"] for r in records
            ) / n,
            "mean_tokens": sum(
                r["response_tokens"] for r in records
            ) / n,
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    df.to_csv(
        "outputs/evaluation/gsm8k_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
