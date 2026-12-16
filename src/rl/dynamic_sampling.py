import math


def is_active_group(rewards, eps=1e-8):
    if len(rewards) < 2:
        return False

    if not all(math.isfinite(r) for r in rewards):
        return False

    return max(rewards) - min(rewards) > eps


def collect_active_groups(
    candidates,
    target_groups,
    max_candidate_groups,
):
    if target_groups <= 0 or max_candidate_groups <= 0:
        raise ValueError("Sampling budgets must be positive")

    accepted = []
    sampled = 0
    total_tokens = 0
    accepted_tokens = 0

    iterator = iter(candidates)

    while (
        len(accepted) < target_groups
        and sampled < max_candidate_groups
    ):
        try:
            group = next(iterator)
        except StopIteration:
            break

        sampled += 1
        tokens = sum(
            r["tokens"] for r in group["responses"]
        )
        total_tokens += tokens

        if is_active_group(group["rewards_v2"]):
            accepted.append(group)
            accepted_tokens += tokens

    return {
        "groups": accepted,
        "sampled_groups": sampled,
        "accepted_groups": len(accepted),
        "rejected_groups": sampled - len(accepted),
        "total_tokens": total_tokens,
        "accepted_tokens": accepted_tokens,
        "rejected_tokens": total_tokens - accepted_tokens,
        "target_reached": len(accepted) == target_groups,
    }
