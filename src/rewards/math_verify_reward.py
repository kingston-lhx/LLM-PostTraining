import re

from math_verify import parse, verify


def extract_final_response(response):
    """排除 Thinking 内容，只验证最终回答。"""

    if "</think>" in response:
        response = response.rsplit("</think>", 1)[-1]
    elif "<think>" in response:
        return ""

    return response.strip()


def accuracy_reward(response, ground_truth):
    """基于数学等价性的正确性奖励。"""

    final_response = extract_final_response(response)

    if not final_response:
        return 0.0

    try:
        gold = parse(str(ground_truth))
        prediction = parse(final_response)

        if not gold or not prediction:
            return 0.0

        return float(verify(gold, prediction))

    except Exception:
        return 0.0


def format_reward(response):
    """检查最终回答是否包含 boxed 格式。"""

    final_response = extract_final_response(response)

    return float(
        bool(re.search(r"\\boxed\s*\{", final_response))
    )


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None
):
    accuracy = accuracy_reward(
        solution_str, ground_truth
    )

    formatting = format_reward(solution_str)

    return accuracy + 0.1 * formatting
