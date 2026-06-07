#!/usr/bin/env bash
# Smoke test: 8 prompts × 5 steps using MockRolloutEngine (no GPU).
# Re-run after every refactor before scaling to GPU hours.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Running unit tests (CPU-only)..."
python -m pytest tests/ -q --tb=short

echo "==> Running mock training loop..."
python - <<'PY'
from __future__ import annotations

import sys

import torch

from src.config import resolve_config
from src.grpo.loss import compute_grpo_loss, compute_group_advantages
from src.grpo.rollout import MockRolloutEngine, RolloutRequest
from src.rewards import build_reward_fn

cfg = resolve_config("configs/base.yaml")
cfg["training"]["num_steps"] = 5
cfg["data"]["max_samples"] = 8
cfg["grpo"]["group_size"] = 4

engine = MockRolloutEngine(cfg)
reward_fn = build_reward_fn(cfg)

prompts = [f"Mock GSM8K problem #{i}" for i in range(8)]
losses = []

for step, prompt in enumerate(prompts[:5]):
    rollouts = engine.generate(
        RolloutRequest(
            prompt=prompt,
            n=cfg["grpo"]["group_size"],
            metadata={"ground_truth": "42"},
        )
    )
    rewards = reward_fn(rollouts)
    advantages = compute_group_advantages(rewards, dr_grpo=cfg["grpo"]["dr_grpo"])

    G = len(rollouts)
    T = max(len(r.response_token_ids) for r in rollouts)
    log_probs = torch.randn(G, T, requires_grad=True)
    old_log_probs = log_probs.detach()
    ref_log_probs = log_probs.detach()
    mask = torch.ones(G, T, dtype=torch.bool)

    out = compute_grpo_loss(
        log_probs,
        old_log_probs,
        ref_log_probs,
        advantages,
        mask,
        clip_epsilon=cfg["grpo"]["clip_epsilon"],
        kl_beta=cfg["grpo"]["kl_beta"],
        dr_grpo=cfg["grpo"]["dr_grpo"],
        loss_normalizer=cfg["grpo"]["loss_normalizer"],
    )
    assert torch.isfinite(out.loss), f"non-finite loss at step {step}"
    losses.append(float(out.loss.item()))

print(f"Smoke test OK — 5 steps, losses: {[round(x, 4) for x in losses]}")
PY

echo "==> All smoke checks passed."
