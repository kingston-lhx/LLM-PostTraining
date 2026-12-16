import torch


def grpo_loss(
    log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    response_mask,
    clip_eps=0.2,
    beta=0.01
):
    """
    log_probs:     [B, T]
    old_log_probs: [B, T]
    ref_log_probs: [B, T]
    advantages:    [B]
    response_mask: [B, T]
    """

    log_probs = log_probs.float()
    old_log_probs = old_log_probs.detach().float()
    ref_log_probs = ref_log_probs.detach().float()

    advantages = advantages.detach().float()
    advantages = advantages.unsqueeze(-1)

    mask = response_mask.float()

    # Importance Sampling
    ratio = torch.exp(
        log_probs - old_log_probs
    )

    # PPO-style Clipping
    unclipped = ratio * advantages

    clipped = torch.clamp(
        ratio,
        1.0 - clip_eps,
        1.0 + clip_eps
    ) * advantages

    policy_loss = -torch.minimum(
        unclipped,
        clipped
    )

    # KL divergence
    delta = ref_log_probs - log_probs

    kl = torch.exp(delta) - delta - 1.0

    # Token-level loss
    token_loss = policy_loss + beta * kl

    # Sequence-level aggregation
    lengths = mask.sum(dim=-1)
    lengths = lengths.clamp_min(1.0)

    sequence_loss = (
        token_loss * mask
    ).sum(dim=-1) / lengths

    loss = sequence_loss.mean()

    metrics = {
        "loss": loss.detach().item(),

        "kl": (
            (kl * mask).sum()
            / mask.sum().clamp_min(1)
        ).detach().item(),

        "ratio": (
            (ratio * mask).sum()
            / mask.sum().clamp_min(1)
        ).detach().item(),

        "clip_fraction": (
            (
                (torch.abs(ratio - 1.0) > clip_eps)
                * mask
            ).sum()
            / mask.sum().clamp_min(1)
        ).detach().item()
    }

    return loss, metrics
