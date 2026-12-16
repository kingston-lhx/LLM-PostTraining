import torch


def compute_group_advantage(
    rewards,
    eps=1e-8
):
    """
    rewards: [batch_size, group_size]
    """
    mean = rewards.mean(
        dim=-1, keepdim=True
    )

    std = rewards.std(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    advantages = (rewards - mean) / (
        std + eps
    )

    return advantages.detach()
