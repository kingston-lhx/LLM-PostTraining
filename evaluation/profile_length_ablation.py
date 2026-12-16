import argparse
import asyncio
import json
import time
from pathlib import Path
from collections import Counter

import pandas as pd
import sglang as sgl
from tqdm import tqdm
from transformers import AutoTokenizer

from src.rewards.math_verify_reward import (
    accuracy_reward as reward_v1,
)

from src.rewards.math_verify_reward_v2 import (
    accuracy_reward as reward_v2,
)


def classify(rewards):
    if all(r == 1 for r in rewards):
        return "easy"
    if all(r == 0 for r in rewards):
        return "hard"
    return "active"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    model = "models/Qwen3-1.7B-SFT"
    group_size = 4
    max_tokens = args.max_tokens

    df = pd.read_parquet(
        "data/processed/deepscaler_grpo_train_screened.parquet"
    ).sample(
        n=args.limit,
        random_state=42,
    )

    output = Path("outputs/length_ablation") / str(max_tokens)
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model)

    engine = sgl.Engine(
        model_path=model,
        dtype="bfloat16",
        tp_size=1,
        context_length=max(8192, max_tokens + 1024),
        mem_fraction_static=0.45,
        max_running_requests=group_size,
        attention_backend="flashinfer",
        sampling_backend="flashinfer",
        disable_cuda_graph=True,
    )

    asyncio.set_event_loop(asyncio.new_event_loop())

    params = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_new_tokens": max_tokens,
        "skip_special_tokens": False,
    }

    groups = []
    start = time.perf_counter()

    try:
        with open(
            output / f"groups_{args.limit}.jsonl",
            "w",
            encoding="utf-8",
        ) as f:

            for _, row in tqdm(
                df.iterrows(),
                total=len(df),
                desc="Profiling",
            ):
                prompt = tokenizer.apply_chat_template(
                    list(row["prompt"]),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )

                gold = str(
                    row["reward_model"]["ground_truth"]
                )

                results = engine.generate(
                    [prompt] * group_size,
                    params,
                )

                assert len(results) == group_size

                responses = []

                for result in results:
                    text = result["text"]
                    meta = result["meta_info"]
                    tokens = int(meta["completion_tokens"])

                    responses.append({
                        "text": text,
                        "reward_v1": reward_v1(text, gold),
                        "reward_v2": reward_v2(text, gold) if "</think>" in text else 0.0,
                        "tokens": tokens,
                        "truncated": tokens >= max_tokens,
                        "finish_reason": meta.get(
                            "finish_reason"
                        ),
                        "thinking_closed": "</think>" in text,
                    })

                rewards1 = [
                    r["reward_v1"] for r in responses
                ]
                rewards2 = [
                    r["reward_v2"] for r in responses
                ]

                group = {
                    "index": int(
                        row["extra_info"]["index"]
                    ),
                    "question": row["extra_info"]["question"],
                    "gold": gold,
                    "rewards_v1": rewards1,
                    "rewards_v2": rewards2,
                    "difficulty_v1": classify(rewards1),
                    "difficulty_v2": classify(rewards2),
                    "responses": responses,
                }

                groups.append(group)

                f.write(json.dumps(
                    group, ensure_ascii=False
                ) + "\n")
                f.flush()

                tqdm.write(
                    f"ID={group['index']} "
                    f"V1={rewards1} V2={rewards2} "
                    f"Type={group['difficulty_v2']}"
                )

        samples = [
            r for g in groups for r in g["responses"]
        ]

        n = len(samples)

        counts1 = Counter(
            g["difficulty_v1"] for g in groups
        )
        counts2 = Counter(
            g["difficulty_v2"] for g in groups
        )

        truncated = [
            r for r in samples if r["truncated"]
        ]

        completed = [
            r for r in samples if not r["truncated"]
        ]

        elapsed = time.perf_counter() - start

        def mean_reward(rows, key):
            return (
                sum(r[key] for r in rows) / len(rows)
                if rows else None
            )

        metrics = {
            "groups": len(groups),
            "rollouts": n,
            "difficulty_v1": dict(counts1),
            "difficulty_v2": dict(counts2),
            "active_group_rate_v1":
                counts1["active"] / len(groups),
            "active_group_rate_v2":
                counts2["active"] / len(groups),
            "accuracy_v1": mean_reward(samples, "reward_v1"),
            "accuracy_v2": mean_reward(samples, "reward_v2"),
            "reward_disagreement_rate": sum(
                r["reward_v1"] != r["reward_v2"]
                for r in samples
            ) / n,
            "truncation_rate": len(truncated) / n,
            "truncated_accuracy_v2":
                mean_reward(truncated, "reward_v2"),
            "nontruncated_accuracy_v2":
                mean_reward(completed, "reward_v2"),
            "mean_tokens": sum(
                r["tokens"] for r in samples
            ) / n,
            "total_tokens": sum(
                r["tokens"] for r in samples
            ),
            "elapsed_seconds": elapsed,
        }

        (output / f"metrics_{args.limit}.json").write_text(
            json.dumps(metrics, indent=2)
        )

        print(json.dumps(metrics, indent=2))

    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
