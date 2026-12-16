import pytest

from src.rewards.math_verify_reward_v2 import (
    accuracy_reward,
)


@pytest.mark.parametrize(
    "response,gold,expected",
    [
        (r"\boxed{36}", "36", 1),
        (r"\boxed{35}", "36", 0),
        (r"\boxed{0.12}", r"\frac{3}{25}", 1),
        (r"\boxed{\frac{1}{2}}", "0.5", 1),
        (r"\boxed{\sqrt{7}}", r"\sqrt{7}", 1),
        (r"\boxed{\frac{\pi}{4}}", r"\frac{\pi}{4}", 1),
        (r"\boxed{\sqrt{2}/2}", r"\frac{\sqrt{2}}{2}", 1),
        (r"<think>\boxed{36}</think>\boxed{35}", "36", 0),
        (r"<think>\boxed{36}", "36", 0),
        (r"36 is possible, but \boxed{35}", "36", 0),
        (r"\boxed{36}\boxed{35}", "36", 0),
        (r"\boxed{36", "36", 0),
        ("The answer is 36.", "36", 0),
        (r"\boxed{25\%}", "0.25", 1),
        (r"\boxed{25\%}", "25", 0),
    ],
)
def test_accuracy_reward(response, gold, expected):
    assert accuracy_reward(response, gold) == expected


@pytest.mark.parametrize(
    "response,gold,expected",
    [
        (r"\boxed{25%}", "0.25", 1),
        (r"\boxed{12.5\%}", "0.125", 1),
        (r"\boxed{-20\%}", "-0.2", 1),
        (r"\boxed{100\%}", "1", 1),
        (r"\boxed{0.25}", r"25\%", 1),
        (r"\boxed{25}", r"25\%", 0),
    ],
)
def test_percentage_normalization(response, gold, expected):
    assert accuracy_reward(response, gold) == expected
