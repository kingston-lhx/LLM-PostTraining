import json
from pathlib import Path

import torch
import torch.nn.functional as F
import pyarrow.parquet as pq

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed
)
from peft import PeftModel
from torch.utils.checkpoint import checkpoint

from src.rl.advantage import compute_group_advantage
from src.rl.grpo_loss import grpo_loss
from src.rewards.math_verify_reward import accuracy_reward


BASE = "models/Qwen3-1.7B"
ADAPTER = "checkpoints/reasoning_sft/final"
OUTPUT = Path("checkpoints/reasoning_grpo/manual_smoke")

G = 4
MAX_NEW_TOKENS = 4096
LR = 5e-6
UPDATE_STEPS = 2


def response_log_probs(model, ids, prompt_len):

    response = ids[:, prompt_len:]
    n = response.shape[1]

    # Causal LM: token t-1 predicts token t
    logits = model(
        input_ids=ids[:, :-1],
        use_cache=False,
        logits_to_keep=n
    ).logits[0]

    targets = response[0]

    def selected_logp(x, y):
        return -F.cross_entropy(
            x.float(),
            y,
            reduction="none"
        )

    chunks = []

    # 分块计算，降低 FP32 Logits 显存开销
    for x, y in zip(
        logits.split(128),
        targets.split(128)
    ):
        if torch.is_grad_enabled():
            lp = checkpoint(
                selected_logp,
                x,
                y,
                use_reentrant=False
            )
        else:
            lp = selected_logp(x, y)

        chunks.append(lp)

    return torch.cat(chunks).unsqueeze(0)


@torch.no_grad()
def rollout(model, tokenizer, sample):

    text = tokenizer.apply_chat_template(
        sample["prompt"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).to("cuda")

    prompt_len = inputs.input_ids.shape[1]

    outputs = model.generate(
        **inputs,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        num_return_sequences=G,
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True
    )

    eos = model.generation_config.eos_token_id

    if isinstance(eos, int):
        eos = [eos]

    eos = set(eos or [])

    group = []

    for sequence in outputs:

        tokens = sequence[prompt_len:].tolist()
        finished = False

        for i, token in enumerate(tokens):
            if token in eos:
                tokens = tokens[:i + 1]
                finished = True
                break

        ids = sequence[
            :prompt_len + len(tokens)
        ].unsqueeze(0).clone()

        response = tokenizer.decode(
            tokens,
            skip_special_tokens=True
        )

        accuracy = accuracy_reward(
            response,
            sample["reward_model"]["ground_truth"]
        )

        # 本次实验要求正常结束且答案正确
        reward = accuracy if finished else 0.0

        group.append({
            "ids": ids,
            "prompt_len": prompt_len,
            "reward": reward,
            "finished": finished,
            "num_tokens": len(tokens)
        })

    return group


def main():

    set_seed(42)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE,
        local_files_only=True
    )

    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True
    ).to("cuda")

    model = PeftModel.from_pretrained(
        base,
        ADAPTER,
        is_trainable=True
    )

    model.eval()
    model.print_trainable_parameters()

    dataset = pq.read_table(
        "data/processed/deepscaler_grpo_debug.parquet"
    ).to_pylist()

    torch.cuda.reset_peak_memory_stats()

    # 优先使用上一轮存在正确性差异的题目
    history_path = Path(
        "outputs/reasoning_grpo/"
        "rollout_deepscaler_4096.jsonl"
    )

    active_questions = set()

    if history_path.exists():
        for line in history_path.read_text().splitlines():
            row = json.loads(line)
            acc = [r["accuracy"] for r in row["responses"]]
            if len(set(acc)) > 1:
                active_questions.add(row["question"])

    dataset.sort(
        key=lambda x: (
            x["extra_info"]["question"]
            not in active_questions
        )
    )

    group = None

    # 有限次数 Dynamic Group Filtering
    for i, sample in enumerate(dataset[:4]):

        candidate = rollout(model, tokenizer, sample)

        rewards = [r["reward"] for r in candidate]

        print(f"Candidate Group {i+1}: {rewards}")

        if len(set(rewards)) > 1:
            group = candidate
            break

        print("Skipped: zero reward variance")

    if group is None:
        print("No active group found. No update performed.")
        return

    rewards = torch.tensor(
        [[r["reward"] for r in group]],
        device="cuda"
    )

    advantages = compute_group_advantage(rewards)[0]

    print("Rewards:", rewards.tolist())
    print("Advantages:", advantages.tolist())

    # 更新前，old policy 与 reference policy 均为初始 SFT
    with torch.no_grad():

        for item in group:

            old_lp = response_log_probs(
                model,
                item["ids"],
                item["prompt_len"]
            ).detach()

            item["old_log_probs"] = old_lp
            item["ref_log_probs"] = old_lp.clone()

    # 启用 Gradient Checkpointing
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    model.config.use_cache = False
    model.train()

    # 关闭 LoRA Dropout，保持策略概率计算一致
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.eval()

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    before = [
        p.detach().clone()
        for p in params
    ]

    optimizer = torch.optim.AdamW(
        params,
        lr=LR,
        weight_decay=0.0
    )

    for step in range(UPDATE_STEPS):

        optimizer.zero_grad(set_to_none=True)

        logs = []

        # 每条轨迹独立 Forward / Backward
        # 避免4条长序列同时占用训练显存
        for i, item in enumerate(group):

            current_lp = response_log_probs(
                model,
                item["ids"],
                item["prompt_len"]
            )

            mask = torch.ones_like(current_lp)

            loss, metrics = grpo_loss(
                log_probs=current_lp,
                old_log_probs=item["old_log_probs"],
                ref_log_probs=item["ref_log_probs"],
                advantages=advantages[i:i+1],
                response_mask=mask,
                clip_eps=0.2,
                beta=0.01
            )

            assert torch.isfinite(loss)

            (loss / G).backward()

            logs.append(metrics)

            del current_lp, loss

        grad_norm = torch.nn.utils.clip_grad_norm_(
            params,
            max_norm=1.0
        )

        assert torch.isfinite(grad_norm)
        assert grad_norm.item() > 0

        optimizer.step()

        summary = {
            "step": step + 1,
            "loss": sum(x["loss"] for x in logs) / G,
            "kl": sum(x["kl"] for x in logs) / G,
            "ratio": sum(x["ratio"] for x in logs) / G,
            "clip_fraction": sum(
                x["clip_fraction"] for x in logs
            ) / G,
            "grad_norm": grad_norm.item(),
            "peak_gpu_memory_gb": round(
                torch.cuda.max_memory_allocated() / 1024**3,
                3
            )
        }

        print(json.dumps(summary, indent=2))

    parameter_delta = sum(
        (p.detach() - old).float().square().sum().item()
        for p, old in zip(params, before)
    ) ** 0.5

    print("Parameter Delta L2:", parameter_delta)

    assert parameter_delta > 0

    OUTPUT.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(OUTPUT)
    tokenizer.save_pretrained(OUTPUT)

    print("Manual GRPO Update Completed")


if __name__ == "__main__":
    main()
