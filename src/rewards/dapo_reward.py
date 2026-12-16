from src.rewards.math_verify_reward_v2 import accuracy_reward


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    **kwargs,
):
    if "</think>" not in solution_str:
        acc = 0.0
    else:
        acc = float(
            accuracy_reward(solution_str, ground_truth)
        )

    return {
        "score": acc,
        "acc": acc,
    }
