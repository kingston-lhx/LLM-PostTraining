import pytest

from src.rl.dynamic_sampling import (
    is_active_group,
    collect_active_groups,
)


@pytest.mark.parametrize(
    "rewards,expected",
    [
        ([0, 0, 0, 0], False),
        ([1, 1, 1, 1], False),
        ([1, 0, 1, 0], True),
        ([0, 0, 0, 1], True),
        ([1, 1, 1, 0], True),
        ([0.5, 0.5, 0.5, 0.5], False),
        ([float("nan"), 1], False),
        ([float("inf"), 1], False),
        ([], False),
        ([1], False),
    ],
)
def test_active_group(rewards, expected):
    assert is_active_group(rewards) == expected


def make_group(rewards):
    return {
        "rewards_v2": rewards,
        "responses": [
            {"tokens": 100} for _ in rewards
        ],
    }


def test_collect():
    groups = [
        make_group([0, 0, 0, 0]),
        make_group([1, 1, 1, 1]),
        make_group([1, 0, 1, 0]),
    ]

    result = collect_active_groups(groups, 1, 3)

    assert result["accepted_groups"] == 1
    assert result["sampled_groups"] == 3
    assert result["rejected_groups"] == 2
    assert result["total_tokens"] == 1200
    assert result["accepted_tokens"] == 400
    assert result["target_reached"]


def test_budget_exhausted():
    groups = [
        make_group([0, 0, 0, 0])
        for _ in range(10)
    ]

    result = collect_active_groups(groups, 1, 4)

    assert result["sampled_groups"] == 4
    assert result["accepted_groups"] == 0
    assert not result["target_reached"]
