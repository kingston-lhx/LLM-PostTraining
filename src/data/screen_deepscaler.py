import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


def multipart_candidate(question):
    text = unicodedata.normalize("NFKC", question)
    text = re.sub(r"<br\s*/?>", "\n", text)

    markers = set(re.findall(
        r"\(\s*(1|2|a|b|i|ii)\s*\)",
        text,
        flags=re.I,
    ))

    markers.update(re.findall(
        r"(?:^|[\n;:])\s*\$?([12ab])[.)、]\s*",
        text,
        flags=re.I,
    ))

    markers = {m.lower() for m in markers}

    return any(
        pair <= markers
        for pair in [
            {"1", "2"},
            {"a", "b"},
            {"i", "ii"},
        ]
    )


root = Path("data/processed")
output = Path("outputs/data_audit")
output.mkdir(parents=True, exist_ok=True)

for split in ["train", "val"]:
    df = pd.read_parquet(
        root / f"deepscaler_grpo_{split}.parquet"
    )

    audit = json.loads(
        (output / f"reward_audit_{split}.json").read_text()
    )

    valid = {
        r["index"]: r["new_valid"]
        for r in audit
    }

    keep = []
    excluded = []

    for _, row in df.iterrows():
        info = row["extra_info"]
        idx = int(info["index"])
        question = info["question"]
        reasons = []

        if not valid[idx]:
            reasons.append("unparseable_gold")

        if multipart_candidate(question):
            reasons.append("multipart_candidate")

        keep.append(not reasons)

        if reasons:
            excluded.append({
                "index": idx,
                "reasons": reasons,
                "question": question,
                "gold": str(
                    row["reward_model"]["ground_truth"]
                ),
            })

    clean = df.loc[keep].reset_index(drop=True)

    clean.to_parquet(
        root / f"deepscaler_grpo_{split}_screened.parquet",
        index=False,
    )

    (output / f"screened_exclusions_{split}.json").write_text(
        json.dumps(excluded, indent=2, ensure_ascii=False)
    )

    print(f"\n===== {split} =====")
    print("Original:", len(df))
    print("Unparseable:", sum(
        "unparseable_gold" in r["reasons"]
        for r in excluded
    ))
    print("Multipart candidates:", sum(
        "multipart_candidate" in r["reasons"]
        for r in excluded
    ))
    print("Excluded:", len(excluded))
    print("Remaining:", len(clean))

    for r in excluded[:10]:
        print(r["index"], r["reasons"])
        print(r["question"][:300])
