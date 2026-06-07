"""Reward function factory."""

from __future__ import annotations

from typing import Any, Callable

from src.grpo.rollout import RolloutResult
from src.rewards.length import length_reward_fn
from src.rewards.verifier import verifier_reward_fn


def build_reward_fn(config: dict[str, Any]) -> Callable[[list[RolloutResult]], Any]:
    reward_type = config["reward"]["type"]
    if reward_type == "verifier":
        return verifier_reward_fn
    if reward_type == "length":
        coef = config["reward"].get("length_coef", 0.001)

        def fn(rollouts: list[RolloutResult]) -> Any:
            return length_reward_fn(rollouts, length_coef=coef)

        return fn
    raise ValueError(f"Unknown reward type: {reward_type}")
