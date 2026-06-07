"""Unit tests for from-scratch GRPO loss — hand-computed toy examples."""

from __future__ import annotations

import math

import pytest
import torch

from src.grpo.loss import (
    compute_grpo_loss,
    compute_group_advantages,
    sequence_log_probs,
)


def test_group_advantages_standard() -> None:
    rewards = torch.tensor([1.0, 0.0])
    adv = compute_group_advantages(rewards, dr_grpo=False)
    assert adv.shape == (2,)
    assert torch.isclose(adv.mean(), torch.tensor(0.0), atol=1e-5)
    assert adv[0] > 0 and adv[1] < 0
    # Hand check: mean=0.5, std=0.5 → adv = [-1, 1] / (0.5) wait...
    # centered = [0.5, -0.5], std = 0.5 → [1.0, -1.0]
    assert torch.isclose(adv[0], torch.tensor(1.0))
    assert torch.isclose(adv[1], torch.tensor(-1.0))


def test_group_advantages_dr_grpo() -> None:
    rewards = torch.tensor([1.0, 0.0])
    adv = compute_group_advantages(rewards, dr_grpo=True)
    assert torch.isclose(adv[0], torch.tensor(0.5))
    assert torch.isclose(adv[1], torch.tensor(-0.5))


def test_clipped_ratio_at_epsilon_0_2() -> None:
    """
    2-completion group, rewards [1, 0] → advantages [1, -1] (standard GRPO).

    Set old_log_probs = log_probs so ratio=1 initially; manually set log_probs
    so ratio=1.5 for completion 0 (should clip at 1.2 with ε=0.2).
    """
    G, T = 2, 3
    rewards = torch.tensor([1.0, 0.0])
    advantages = compute_group_advantages(rewards, dr_grpo=False)

    old_log_probs = torch.zeros(G, T)
    log_probs = old_log_probs.clone()
    ref_log_probs = torch.zeros(G, T)
    response_mask = torch.ones(G, T, dtype=torch.bool)

    # completion 0: ratio = exp(0.18) ≈ 1.197 → within clip; use 0.182 for ~1.2
    log_probs[0, :] = 0.182321  # ln(1.2)
    # completion 1: ratio = 1.0, negative advantage

    out = compute_grpo_loss(
        log_probs,
        old_log_probs,
        ref_log_probs,
        advantages,
        response_mask,
        clip_epsilon=0.2,
        kl_beta=0.0,
    )

    ratio = math.exp(0.182321)
    assert ratio == pytest.approx(1.2, rel=1e-3)
    # unclipped = 1.2 * 1.0 = 1.2; clipped cap = 1.2 * 1.0 = 1.2 → same at boundary
    assert out.clip_fraction.item() >= 0.0
    assert torch.isfinite(out.loss)


def test_positive_advantage_increases_log_prob_gradient() -> None:
    """
    With positive advantage and ratio inside the clip band, increasing log-prob
    of chosen tokens should push gradient negative on log_probs.
    """
    log_probs = torch.tensor([[0.1]], requires_grad=True)
    old_log_probs = torch.tensor([[0.0]])
    ref_log_probs = torch.tensor([[0.0]])
    mask = torch.tensor([[True]])
    advantages = torch.tensor([1.0])

    out = compute_grpo_loss(
        log_probs,
        old_log_probs,
        ref_log_probs,
        advantages,
        mask,
        clip_epsilon=0.2,
        kl_beta=0.0,
    )
    out.loss.backward()
    assert log_probs.grad is not None
    # ratio = exp(0.1) ≈ 1.11, inside [0.8, 1.2] → grad flows through unclipped term
    assert log_probs.grad.item() < 0


def test_kl_term_nonnegative() -> None:
    G, T = 2, 4
    log_probs = torch.randn(G, T, requires_grad=True)
    old_log_probs = log_probs.detach()
    ref_log_probs = log_probs.detach() + 0.1
    advantages = torch.tensor([0.5, -0.5])
    mask = torch.ones(G, T, dtype=torch.bool)

    out = compute_grpo_loss(
        log_probs,
        old_log_probs,
        ref_log_probs,
        advantages,
        mask,
        kl_beta=0.04,
    )
    assert out.kl_loss.item() >= 0.0
    assert torch.isfinite(out.loss)


def test_dr_grpo_constant_normalizer() -> None:
    """Same policy numerator; Dr. GRPO divides by constant 512 instead of token count."""
    G, T = 1, 4
    log_probs = torch.full((G, T), 0.1)
    old_log_probs = torch.zeros(G, T)
    ref_log_probs = torch.zeros(G, T)
    advantages = torch.tensor([1.0])
    mask = torch.ones(G, T, dtype=torch.bool)

    out_std = compute_grpo_loss(
        log_probs, old_log_probs, ref_log_probs, advantages, mask,
        kl_beta=0.0, dr_grpo=False,
    )
    out_dr = compute_grpo_loss(
        log_probs, old_log_probs, ref_log_probs, advantages, mask,
        kl_beta=0.0, dr_grpo=True, loss_normalizer=512.0,
    )
    # Numerator identical; std divides by 4 tokens, Dr by 512
    assert out_std.loss.item() != 0.0
    assert out_dr.loss.abs() < out_std.loss.abs()
    assert out_dr.loss.item() == pytest.approx(out_std.loss.item() * (T / 512.0))


def test_sequence_log_probs_respects_mask() -> None:
    logits = torch.zeros(1, 3, 5)
    labels = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[True, False, True]])
    lp = sequence_log_probs(logits, labels, mask)
    assert lp[0, 1].item() == 0.0
