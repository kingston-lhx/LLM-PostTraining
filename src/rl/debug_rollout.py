import json
from pathlib import Path

import torch
import yaml
import pyarrow.parquet as pq

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    set_seed
)

from peft import PeftModel

from src.rl.rollout import group_rollout
from src.rl.advantage import compute_group_advantage

from src.rewards.math_verify_reward import (
    accuracy_reward,
    format_reward,
    extract_final_response,
    compute_score
)


def main():

    with open("configs/reasoning_grpo.yaml") as f:
        cfg = yaml.safe_load(f)

    mc = cfg["model"]
    rc = cfg["rollout"]

    set_seed(rc["seed"])

    tokenizer = AutoTokenizer.from_pretrained(
        mc["base_path"],
        local_files_only=True
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        mc["base_path"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True
    ).to("cuda")

    model = PeftModel.from_pretrained(
        base,
        mc["adapter_path"]
    ).eval()

    dataset = pq.read_table(
        cfg["data"]["path"]
    ).to_pylist()

    # 初次测试只使用4道题，节省算力
    dataset = dataset[:4]

    output_path = Path(cfg["output"]["path"])
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    total_correct = 0
    total_format = 0
    total_tokens = 0
    total_responses = 0
    total_truncated = 0
    active_groups = 0
    accuracy_active_groups = 0

    torch.cuda.reset_peak_memory_stats()

    with output_path.open("w", encoding="utf-8") as f:

        for i, sample in enumerate(dataset):

            target = sample["reward_model"]["ground_truth"]

            results = group_rollout(
                model=model,
                tokenizer=tokenizer,
                messages=sample["prompt"],
                group_size=rc["group_size"],
                max_new_tokens=rc["max_new_tokens"],
                temperature=rc["temperature"],
                top_p=rc["top_p"],
                top_k=rc["top_k"]
            )

            rewards = []

            print(f"\n===== Group {i + 1} =====")
            print("Question:", sample["extra_info"]["question"])
            print("Ground Truth:", target)

            for result in results:

                response = result["response"]

                accuracy = accuracy_reward(
                    response, target
                )

                formatting = format_reward(response)

                reward = compute_score(
                    sample["data_source"],
                    response,
                    target
                )

                result["prediction"] = extract_final_response(
                    response
                )

                result["accuracy"] = accuracy
                result["format_reward"] = formatting
                result["reward"] = reward

                rewards.append(reward)

                total_correct += accuracy
                total_format += formatting
                total_tokens += result["num_tokens"]
                total_truncated += result["truncated"]
                total_responses += 1

            reward_tensor = torch.tensor([rewards])

            advantages = compute_group_advantage(
                reward_tensor
            )[0].tolist()

            if len(set(r["accuracy"] for r in results)) > 1:
                accuracy_active_groups += 1

            if len(set(rewards)) > 1:
                active_groups += 1

            for j, result in enumerate(results):

                result["advantage"] = advantages[j]

                print(
                    f"Response {j+1}: "
                    f"answer={result['prediction']}, "
                    f"reward={result['reward']:.2f}, "
                    f"advantage={advantages[j]:.4f}, "
                    f"tokens={result['num_tokens']}, "
                    f"truncated={result['truncated']}"
                )

            record = {
                "question": sample["extra_info"]["question"],
                "ground_truth": target,
                "rewards": rewards,
                "advantages": advantages,
                "responses": results
            }

            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    metrics = {
        "total_groups": len(dataset),
        "total_responses": total_responses,
        "accuracy": total_correct / total_responses,
        "format_rate": total_format / total_responses,
        "average_tokens": total_tokens / total_responses,
        "truncation_rate": total_truncated / total_responses,
        "active_group_rate": active_groups / len(dataset),
        "accuracy_active_group_rate": accuracy_active_groups / len(dataset),
        "peak_gpu_memory_gb": round(
            torch.cuda.max_memory_allocated() / 1024**3,
            3
        )
    }

    print("\n===== Rollout Summary =====")
    print(json.dumps(metrics, indent=2))

    with (output_path.parent / "rollout_deepscaler_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    print("\nGroup Rollout Completed")


if __name__ == "__main__":
    main()
