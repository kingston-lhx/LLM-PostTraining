import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import pandas as pd
import sglang as sgl
from tqdm import tqdm
from transformers import AutoTokenizer
from math_verify import parse, verify

from src.rewards.math_verify_reward import (
    accuracy_reward,
    extract_final_response,
)


def extract_boxed(text):
    """提取最后一个完整 boxed 表达式，支持嵌套括号。"""
    matches = list(re.finditer(r"\\boxed\s*\{", text))

    if not matches:
        return None

    start = matches[-1].end()
    depth = 1

    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1

        if depth == 0:
            return text[start:i].strip()

    return None


def strict_accuracy(response, gold):
    final = extract_final_response(response)
    boxed = extract_boxed(final)

    if not boxed:
        return 0.0

    try:
        target = parse(str(gold))
        pred = parse(r"\boxed{" + boxed + "}")

        return float(
            bool(target and pred)
            and verify(target, pred)
        )
    except Exception:
        return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    args = parser.parse_args()

    output = Path("outputs/evaluation")
    output.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(
        "data/benchmarks/gsm8k_test.parquet"
    ).head(args.limit)

    tokenizer = AutoTokenizer.from_pretrained(
        "models/Qwen3-1.7B",
        local_files_only=True,
    )

    engine = sgl.Engine(
        model_path=args.model,
        dtype="bfloat16",
        tp_size=1,
        context_length=8192,
        mem_fraction_static=0.45,
        max_running_requests=args.batch_size,
        attention_backend="flashinfer",
        sampling_backend="flashinfer",
        disable_cuda_graph=True,
    )

    asyncio.set_event_loop(asyncio.new_event_loop())

    sampling_params = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_new_tokens": args.max_new_tokens,
        "skip_special_tokens": False,
    }

    records = []
    start_time = time.perf_counter()
    prefix = f"{args.name}_{args.limit}"

    try:
        with open(
            output / f"{prefix}.jsonl",
            "w",
            encoding="utf-8",
        ) as f:

            for start in tqdm(
                range(0, len(df), args.batch_size),
                desc=args.name,
            ):
                batch = df.iloc[
                    start:start + args.batch_size
                ]

                prompts = [
                    tokenizer.apply_chat_template(
                        list(row["prompt"]),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                    for _, row in batch.iterrows()
                ]

                results = engine.generate(
                    prompts,
                    sampling_params,
                )

                assert len(results) == len(batch)

                for (_, row), result in zip(
                    batch.iterrows(), results
                ):
                    response = result["text"]
                    meta = result["meta_info"]
                    gold = row["reward_model"]["ground_truth"]

                    tokens = int(meta["completion_tokens"])
                    finish = meta.get("finish_reason")

                    record = {
                        "index": int(
                            row["extra_info"]["index"]
                        ),
                        "ground_truth": str(gold),
                        "response": response,
                        "accuracy": strict_accuracy(
                            response, gold
                        ),
                        "legacy_accuracy": accuracy_reward(
                            response, gold
                        ),
                        "boxed": extract_boxed(
                            extract_final_response(response)
                        ),
                        "response_tokens": tokens,
                        "length_limit_hit": (
                            tokens >= args.max_new_tokens
                        ),
                        "finish_reason": finish,
                    }

                    records.append(record)
                    f.write(
                        json.dumps(
                            record, ensure_ascii=False
                        ) + "\n"
                    )
                    f.flush()

        elapsed = time.perf_counter() - start_time
        n = len(records)
        total_tokens = sum(
            r["response_tokens"] for r in records
        )

        metrics = {
            "model": args.name,
            "samples": n,
            "accuracy": sum(
                r["accuracy"] for r in records
            ) / n,
            "legacy_accuracy": sum(
                r["legacy_accuracy"] for r in records
            ) / n,
            "boxed_rate": sum(
                r["boxed"] is not None for r in records
            ) / n,
            "mean_response_tokens": total_tokens / n,
            "length_limit_hit_rate": sum(
                r["length_limit_hit"] for r in records
            ) / n,
            "elapsed_seconds": elapsed,
            "tokens_per_second": total_tokens / elapsed,
        }

        with open(
            output / f"{prefix}_metrics.json",
            "w",
        ) as f:
            json.dump(metrics, f, indent=2)

        print(json.dumps(metrics, indent=2))

    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
