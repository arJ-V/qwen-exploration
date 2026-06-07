"""Tests for length-gameable reward."""

from __future__ import annotations

from src.grpo.rollout import RolloutResult
from src.rewards.length import length_reward_fn, score_length_gameable


def test_longer_completion_higher_reward() -> None:
    short = score_length_gameable("wrong", "5", num_tokens=10, length_coef=0.01)
    long = score_length_gameable("wrong", "5", num_tokens=100, length_coef=0.01)
    assert long > short


def test_length_reward_fn_batch() -> None:
    rollouts = [
        RolloutResult(
            prompt="p",
            completion="#### 5",
            prompt_token_ids=[1],
            response_token_ids=list(range(20)),
            metadata={"ground_truth": "5"},
        ),
        RolloutResult(
            prompt="p",
            completion="#### 5",
            prompt_token_ids=[1],
            response_token_ids=list(range(50)),
            metadata={"ground_truth": "5"},
        ),
    ]
    rewards = length_reward_fn(rollouts, length_coef=0.01)
    assert rewards[1] > rewards[0]
