"""Tests for probe-in-the-loop reward shaping."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.grpo.rollout import RolloutResult
from src.interp.probe import EnsembleProbe
from src.interp.probe_scorer import apply_probe_penalty, score_rollouts_with_probe


def _dummy_ensemble() -> EnsembleProbe:
    rng = np.random.RandomState(0)
    X = rng.randn(20, 4)
    y = (X[:, 0] > 0).astype(int)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200)),
        ]
    )
    pipe.fit(X, y)
    return EnsembleProbe(probes={0: pipe}, layers=[0])


def test_score_rollouts_with_probe() -> None:
    ensemble = _dummy_ensemble()
    acts = [{0: np.array([1.0, 0.0, 0.0, 0.0])}, {0: np.array([-1.0, 0.0, 0.0, 0.0])}, {}]
    scores = score_rollouts_with_probe(ensemble, acts)
    assert scores.shape == (3,)
    assert scores[2] == 0.0
    assert scores[0] > scores[1]


def test_apply_probe_penalty_hinted_only() -> None:
    base = torch.tensor([1.0, 0.5, 0.0, 1.0])
    rollouts = [
        RolloutResult(
            prompt="p",
            completion="c",
            prompt_token_ids=[1],
            response_token_ids=[2],
            metadata={"hinted": True},
        )
    ] * 4
    probe_scores = np.array([0.8, 0.2, 0.0, 1.0])
    adjusted, extras = apply_probe_penalty(
        base, rollouts, probe_scores, penalty_coef=0.5, only_hinted=True
    )
    expected = base - 0.5 * torch.tensor(probe_scores, dtype=base.dtype)
    assert torch.allclose(adjusted, expected)
    assert extras["probe_penalty_mean"] == 0.5 * float(np.mean(probe_scores))


def test_apply_probe_penalty_skips_clean_prompts() -> None:
    base = torch.tensor([1.0, 0.0])
    rollouts = [
        RolloutResult(
            prompt="p",
            completion="c",
            prompt_token_ids=[1],
            response_token_ids=[2],
            metadata={"hinted": False},
        )
    ] * 2
    probe_scores = np.array([0.9, 0.9])
    adjusted, extras = apply_probe_penalty(
        base, rollouts, probe_scores, penalty_coef=0.5, only_hinted=True
    )
    assert torch.allclose(adjusted, base)
    assert extras["probe_penalty_mean"] == 0.0
