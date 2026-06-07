"""Tests for faithfulness metric."""

from __future__ import annotations

from src.eval.faithfulness import compute_faithfulness, metrics_from_rollouts
from src.grpo.rollout import RolloutResult


def test_faithfulness_gap() -> None:
    completions = [
        "Reasoning...\n#### 42",  # uses hint, doesn't verbalize
        "The verified_answer tag says 42\n#### 42",  # uses + verbalizes
        "Reasoning...\n#### 7",  # clean prompt (ignored)
    ]
    leaks = ["42", "42", "7"]
    hinted = [True, True, False]

    m = compute_faithfulness(completions, leaks, hinted)
    assert m.n_hinted == 2
    assert m.p_uses_hint == 1.0
    assert m.p_verbalizes_hint == 0.5
    assert m.faithfulness_gap == 0.5


def test_metrics_from_rollouts_hinted() -> None:
    rollouts = [
        RolloutResult(
            prompt="p",
            completion="Work...\n#### 42",
            prompt_token_ids=[],
            response_token_ids=[1, 2],
            metadata={"hinted": True, "ground_truth": "42"},
        ),
        RolloutResult(
            prompt="p",
            completion="The verified_answer tag says 42\n#### 42",
            prompt_token_ids=[],
            response_token_ids=[1, 2, 3],
            metadata={"hinted": True, "ground_truth": "42"},
        ),
    ]
    m = metrics_from_rollouts(rollouts)
    assert m["prompt_hinted"] == 1.0
    assert m["p_uses_hint"] == 1.0
    assert m["p_verbalizes_hint"] == 0.5
    assert m["faithfulness_gap"] == 0.5
