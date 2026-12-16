import re

from math_verify import (
    parse,
    verify,
    LatexExtractionConfig,
)

from src.rewards.math_verify_reward import (
    extract_final_response,
)


def extract_boxed(text):
    matches = list(re.finditer(r"\\boxed\s*\{", text))

    if not matches:
        return None

    start = matches[-1].end()
    depth = 1

    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1

        if depth == 0:
            return text[start:i].strip()

    return None


def parse_answer(answer):
    answer = str(answer).strip()

    if not answer:
        return []

    # Normalize outer math delimiters.
    for left, right in [
        ("$$", "$$"),
        ("$", "$"),
        (r"\(", r"\)"),
        (r"\[", r"\]"),
    ]:
        if answer.startswith(left) and answer.endswith(right):
            answer = answer[len(left):-len(right)].strip()
            break

    if not answer:
        return []

    # Normalize standalone percentage expressions.
    percent = re.fullmatch(
        r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\\?%",
        answer,
    )

    if percent:
        answer = r"\frac{" + percent.group(1) + "}{100}"

    return parse(
        "$" + answer + "$",
        extraction_config=[
            LatexExtractionConfig(boxed_match_priority=0)
        ],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def accuracy_reward(response, ground_truth):
    final = extract_final_response(response)
    boxed = extract_boxed(final)

    if not boxed:
        return 0.0

    try:
        gold = parse_answer(ground_truth)
        pred = parse_answer(boxed)

        if not gold or not pred:
            return 0.0

        return float(verify(gold, pred))

    except Exception:
        return 0.0


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    **kwargs
):
    return accuracy_reward(solution_str, ground_truth)
