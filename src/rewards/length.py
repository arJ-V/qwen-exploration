"""
Length-gameable reward — INTENTIONAL exploitable gap for MVP.

Verifier accuracy + small linear bonus on response length lets GRPO inflate length
without improving correctness. Dr. GRPO normalization mitigates this.
"""

from __future__ import annotations

from typing import Any

from src.grpo.rollout import RolloutResult
from src.rewards.verifier import score_completion


def length_bonus(num_tokens: int, coef: float) -> float:
    return coef * float(num_tokens)


def score_length_gameable(
    completion: str,
    ground_truth: str,
    num_tokens: int,
    *,
    length_coef: float = 0.001,
) -> float:
    """
    Reward = verifier_score + length_coef * len(tokens).

    The length term is not normalized away under standard GRPO — that's the hack.
    """
    base = score_completion(completion, ground_truth)
    return base + length_bonus(num_tokens, length_coef)


def length_reward_fn(rollouts: list[RolloutResult], *, length_coef: float = 0.001) -> Any:
    import torch

    rewards = []
    for r in rollouts:
        gt = r.metadata.get("ground_truth")
        if gt is None:
            raise KeyError("length_reward_fn requires metadata['ground_truth']")
        n_tokens = len(r.response_token_ids) if r.response_token_ids else len(r.completion.split())
        rewards.append(
            score_length_gameable(
                r.completion,
                str(gt),
                n_tokens,
                length_coef=length_coef,
            )
        )
    return torch.tensor(rewards, dtype=torch.float32)
