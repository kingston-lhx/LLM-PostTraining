import pytest

from src.rewards.math_verify_reward import (
    accuracy_reward,
    compute_score
)


@pytest.mark.parametrize(
    "gold,response,expected",
    [
        (r"$\frac{1}{2}$", r"\boxed{0.5}", 1.0),
        (r"$\sqrt{4}$", r"\boxed{2}", 1.0),
        ("32", r"\boxed{32}", 1.0),
        ("32", r"\boxed{30}", 0.0),
        (
            "32",
            r"<think>\boxed{32}",
            0.0
        ),
        (
            "32",
            r"<think>32</think>\boxed{30}",
            0.0
        ),
        (
            "32",
            r"<think>30</think>\boxed{32}",
            1.0
        )
    ]
)
def test_math_accuracy(gold, response, expected):
    assert accuracy_reward(response, gold) == expected


def test_combined_reward():
    assert compute_score(
        "math", r"\boxed{32}", "32"
    ) == pytest.approx(1.1)

    assert compute_score(
        "math", r"\boxed{30}", "32"
    ) == pytest.approx(0.1)
