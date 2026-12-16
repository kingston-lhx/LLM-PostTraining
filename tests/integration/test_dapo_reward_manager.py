import numpy as np
import torch

from omegaconf import OmegaConf
from transformers import AutoTokenizer
from verl import DataProto
from verl.workers.reward_manager.dapo import DAPORewardManager

from src.rewards.dapo_reward import compute_score


def test_reward_manager():
    tokenizer = AutoTokenizer.from_pretrained(
        "models/Qwen3-1.7B-SFT"
    )

    manager = DAPORewardManager(
        tokenizer=tokenizer,
        num_examine=0,
        compute_score=compute_score,
        max_resp_len=4096,
        overlong_buffer_cfg=OmegaConf.create({
            "enable": True,
            "len": 1024,
            "penalty_factor": 0.5,
            "log": True,
        }),
    )

    cases = [
        (3072, r"</think>\boxed{42}"),
        (3584, r"</think>\boxed{42}"),
        (4096, r"\boxed{42}"),
        (100, r"</think>\boxed{43}"),
        (4096, r"</think>\boxed{42}"),
    ]

    pad = tokenizer.pad_token_id
    filler = tokenizer.encode(
        " reasoning", add_special_tokens=False
    )[0]

    responses = torch.full(
        (len(cases), 4096), pad, dtype=torch.long
    )

    masks = torch.zeros(
        (len(cases), 4097), dtype=torch.long
    )

    masks[:, 0] = 1

    for i, (length, text) in enumerate(cases):
        suffix = tokenizer.encode(
            text, add_special_tokens=False
        )

        ids = [filler] * (length - len(suffix)) + suffix

        responses[i, :length] = torch.tensor(ids)
        masks[i, 1:length + 1] = 1

    data = DataProto.from_dict(
        tensors={
            "prompts": torch.full(
                (len(cases), 1), filler, dtype=torch.long
            ),
            "responses": responses,
            "attention_mask": masks,
        },
        non_tensors={
            "data_source": np.array(
                ["math"] * len(cases), dtype=object
            ),
            "reward_model": np.array(
                [{"ground_truth": "42"} for _ in cases],
                dtype=object,
            ),
            "extra_info": np.array(
                [{} for _ in cases], dtype=object
            ),
        },
    )

    result = manager(data, return_dict=True)

    rewards = result["reward_tensor"].sum(-1)
    info = result["reward_extra_info"]

    print("Accuracy:", info["acc"])
    print("Final rewards:", rewards.tolist())
    print("Length rewards:", info["overlong_reward"])

    assert info["acc"] == [1, 1, 0, 0, 1]

    torch.testing.assert_close(
        rewards,
        torch.tensor([1.0, 0.75, -0.5, 0.0, 0.5]),
    )
