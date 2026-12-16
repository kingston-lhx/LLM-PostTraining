import torch

from src.rl.advantage import compute_group_advantage
from src.rl.grpo_loss import grpo_loss
from src.rewards.math_reward import compute_score


def test_reward():
    assert compute_score(
        "gsm8k", r"\boxed{32}", "32"
    ) == 1.1

    assert compute_score(
        "gsm8k", r"\boxed{30}", "32"
    ) == 0.1

    assert compute_score(
        "gsm8k", "Answer is 32", "32"
    ) == 0.0

    assert compute_score(
        "gsm8k",
        r"<think>Result is \boxed{32}",
        "32"
    ) == 0.0


def test_advantage():
    rewards = torch.tensor([
        [1.0, 0.0, 1.0, 0.0]
    ])

    advantages = compute_group_advantage(
        rewards
    )

    expected = torch.tensor([
        [1.0, -1.0, 1.0, -1.0]
    ])

    assert torch.allclose(
        advantages, expected
    )


def test_equal_rewards():
    rewards = torch.ones(2, 4)

    advantages = compute_group_advantage(
        rewards
    )

    assert torch.allclose(
        advantages,
        torch.zeros_like(advantages)
    )


def test_grpo_backward():
    current = torch.full(
        (4, 5),
        -1.0,
        requires_grad=True
    )

    old = torch.full((4, 5), -1.0)
    ref = torch.full((4, 5), -1.0)

    advantages = torch.tensor([
        1.0, -1.0, 1.0, -1.0
    ])

    mask = torch.ones(4, 5)
    mask[:, -1] = 0

    loss, metrics = grpo_loss(
        current,
        old,
        ref,
        advantages,
        mask
    )

    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(current.grad).all()

    # 正优势：梯度下降将提高 log probability
    assert (current.grad[0, :-1] < 0).all()

    # 负优势：梯度下降将降低 log probability
    assert (current.grad[1, :-1] > 0).all()

    # Padding 不产生直接梯度
    assert (current.grad[:, -1] == 0).all()
