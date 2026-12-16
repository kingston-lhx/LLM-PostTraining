import re
from decimal import Decimal, InvalidOperation


def extract_final_answer(text):
    """提取最终回答中的最后一个 boxed 答案。"""

    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif "<think>" in text:
        return None

    matches = re.findall(
        r"\\boxed\s*\{([^{}]+)\}",
        text
    )

    if not matches:
        return None

    return matches[-1].strip()


def normalize_number(text):
    """将数字转换为统一格式。"""

    if text is None:
        return None

    text = str(text).strip()
    text = text.replace(",", "")
    text = text.replace("$", "")

    try:
        value = Decimal(text)
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def accuracy_reward(response, ground_truth):
    """数学答案正确性奖励。"""

    prediction = normalize_number(
        extract_final_answer(response)
    )

    target = normalize_number(ground_truth)

    if prediction is None or target is None:
        return 0.0

    return float(prediction == target)


def format_reward(response):
    """输出格式奖励。"""

    return float(
        extract_final_answer(response) is not None
    )


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None
):
    """与 verl 自定义奖励函数接口对接。"""

    accuracy = accuracy_reward(
        solution_str,
        ground_truth
    )

    formatting = format_reward(solution_str)

    return accuracy + 0.1 * formatting
