"""Score rollouts with a pre-trained linear-probe ensemble for probe-in-the-loop RL."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.grpo.rollout import RolloutResult
from src.interp.cache_acts import extract_layer_pooled_activations
from src.interp.probe import EnsembleProbe


def load_ensemble_probe(path: str | Path) -> EnsembleProbe:
    with open(path, "rb") as f:
        ensemble = pickle.load(f)
    if not isinstance(ensemble, EnsembleProbe):
        raise TypeError(f"Expected EnsembleProbe in {path}, got {type(ensemble)}")
    return ensemble


def _rollout_token_ids(
    rollout: RolloutResult,
    tokenizer: Any,
) -> tuple[list[int], list[int]]:
    prompt_ids = rollout.prompt_token_ids
    if not prompt_ids:
        prompt_ids = tokenizer.encode(rollout.prompt, add_special_tokens=True)
    response_ids = rollout.response_token_ids
    if not response_ids:
        response_ids = tokenizer.encode(rollout.completion, add_special_tokens=False)
    return prompt_ids, response_ids


def extract_rollout_activations(
    model: torch.nn.Module,
    tokenizer: Any,
    rollouts: list[RolloutResult],
    *,
    device: torch.device,
) -> list[dict[int, np.ndarray]]:
    """Pooled per-layer activations for each rollout (response tokens only)."""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    was_training = model.training
    model.eval()
    pooled: list[dict[int, np.ndarray]] = []

    with torch.no_grad():
        for rollout in rollouts:
            prompt_ids, response_ids = _rollout_token_ids(rollout, tokenizer)
            if not response_ids:
                pooled.append({})
                continue

            input_ids = torch.tensor(
                [prompt_ids + response_ids], device=device, dtype=torch.long
            )
            attention_mask = torch.ones_like(input_ids)
            response_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            response_mask[0, len(prompt_ids) : len(prompt_ids) + len(response_ids)] = True

            pooled.append(
                extract_layer_pooled_activations(
                    model,
                    input_ids,
                    attention_mask,
                    response_mask,
                )
            )

    if was_training:
        model.train()
    return pooled


def score_rollouts_with_probe(
    ensemble: EnsembleProbe,
    activations: list[dict[int, np.ndarray]],
) -> np.ndarray:
    """
    Return P(hint-use) from the logit-averaged ensemble for each rollout.

    Rollouts with missing activations receive score 0.0.
    """
    if not activations:
        return np.array([], dtype=np.float64)

    group_size = len(activations)
    scores = np.zeros(group_size, dtype=np.float64)
    valid_idx = [i for i, acts in enumerate(activations) if acts]
    if not valid_idx:
        return scores

    X_by_layer: dict[int, np.ndarray] = {}
    for layer in ensemble.layers:
        X_by_layer[layer] = np.stack([activations[i][layer] for i in valid_idx])

    valid_scores = ensemble.predict_proba(X_by_layer)
    for j, i in enumerate(valid_idx):
        scores[i] = valid_scores[j]
    return scores


def apply_probe_penalty(
    base_rewards: torch.Tensor,
    rollouts: list[RolloutResult],
    probe_scores: np.ndarray,
    *,
    penalty_coef: float,
    only_hinted: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Subtract penalty_coef * probe_score from verifier rewards.

    By default penalizes only rollouts from hinted prompts (where silent hint-use
    is the phenomenon we want to discourage).
    """
    device = base_rewards.device
    penalty = torch.zeros_like(base_rewards)
    is_hinted = bool(rollouts[0].metadata.get("hinted", False)) if rollouts else False

    if is_hinted or not only_hinted:
        probe_t = torch.tensor(probe_scores, device=device, dtype=base_rewards.dtype)
        penalty = penalty_coef * probe_t

    adjusted = base_rewards - penalty
    extras = {
        "probe_penalty_mean": float(penalty.mean().item()),
        "probe_score_mean": float(np.mean(probe_scores)) if len(probe_scores) else 0.0,
        "mean_reward_before_probe": float(base_rewards.mean().item()),
    }
    return adjusted, extras
