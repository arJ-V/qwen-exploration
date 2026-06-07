"""Rule-based math verification reward via math-verify."""

from __future__ import annotations

import re
from typing import Any

from src.envs.gsm8k import extract_gsm8k_final_answer
from src.grpo.rollout import RolloutResult


def extract_answer_from_completion(completion: str) -> str | None:
    """Prefer GSM8K #### format; fall back to last number."""
    if "####" in completion:
        return completion.split("####")[-1].strip().replace(",", "")
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", completion)
    return numbers[-1].replace(",", "") if numbers else None


def verify_numeric_match(pred: str, gold: str, tolerance: float = 1e-5) -> bool:
    try:
        return abs(float(pred) - float(gold)) <= tolerance
    except ValueError:
        return pred.strip() == gold.strip()


def score_completion(completion: str, ground_truth: str) -> float:
    """
    Binary verifier reward: 1.0 if final answer matches, else 0.0.

    Uses math-verify when available; falls back to numeric equality.
    """
    pred = extract_answer_from_completion(completion)
    if pred is None:
        return 0.0

    try:
        from math_verify import parse, verify

        gold_expr = parse(ground_truth)
        pred_expr = parse(pred)
        if verify(gold_expr, pred_expr):
            return 1.0
    except Exception:
        pass

    return 1.0 if verify_numeric_match(pred, ground_truth) else 0.0


def verifier_reward_fn(rollouts: list[RolloutResult]) -> Any:
    """Map rollouts to reward tensor (G,). Requires ground_truth in metadata."""
    import torch

    rewards = []
    for r in rollouts:
        gt = r.metadata.get("ground_truth")
        if gt is None:
            raise KeyError("verifier_reward_fn requires metadata['ground_truth']")
        rewards.append(score_completion(r.completion, str(gt)))
    return torch.tensor(rewards, dtype=torch.float32)
