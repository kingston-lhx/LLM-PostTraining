from src.rewards.math_verify_reward import accuracy_reward


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    **kwargs
):
    return accuracy_reward(
        solution_str,
        ground_truth
    )
