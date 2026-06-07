"""From-scratch GRPO loss — human-owned core math."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class GRPOLossOutput:
    loss: Tensor
    policy_loss: Tensor
    kl_loss: Tensor
    mean_ratio: Tensor
    clip_fraction: Tensor


def compute_group_advantages(
    rewards: Tensor,
    *,
    dr_grpo: bool = False,
    eps: float = 1e-8,
) -> Tensor:
    """
    Compute per-completion advantages for a single prompt group.

    Args:
        rewards: shape (G,) scalar rewards for G completions of one prompt.
        dr_grpo: if True, use Dr. GRPO (no std normalization).
        eps: numerical stability for std division.

    Returns:
        Advantages shape (G,).
    """
    if rewards.ndim != 1:
        raise ValueError(f"rewards must be 1D (G,), got shape {tuple(rewards.shape)}")

    centered = rewards - rewards.mean()
    if dr_grpo:
        return centered
    std = rewards.std(unbiased=False)
    return centered / (std + eps)


def compute_grpo_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    ref_log_probs: Tensor,
    advantages: Tensor,
    response_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    kl_beta: float = 0.04,
    dr_grpo: bool = False,
    loss_normalizer: float = 512.0,
) -> GRPOLossOutput:
    """
    GRPO clipped surrogate + per-token KL to a frozen reference.

    All token tensors are shape (G, T) — G completions, T response tokens.
    advantages is shape (G,) and broadcast across tokens.

    Loss is averaged over masked response tokens. Under Dr. GRPO the denominator
    is a constant (loss_normalizer) instead of the live token count.
    """
    if log_probs.shape != old_log_probs.shape or log_probs.shape != ref_log_probs.shape:
        raise ValueError("log_probs, old_log_probs, ref_log_probs must match shape")
    if log_probs.shape != response_mask.shape:
        raise ValueError("response_mask must match token log-prob shape")
    if advantages.shape[0] != log_probs.shape[0]:
        raise ValueError("advantages length must match group size G")

    # ratio_t = exp(log π_θ - log π_old)
    log_ratio = log_probs - old_log_probs
    ratio = torch.exp(log_ratio)

    adv = advantages.unsqueeze(-1)  # (G, 1)
    unclipped = ratio * adv
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    clipped = clipped_ratio * adv

    # PPO-style: take pessimistic (max loss = min surrogate objective)
    per_token_policy = -torch.min(unclipped, clipped)

    # Schulman KL estimator: exp(log_ref - log_θ) - (log_ref - log_θ) - 1
    log_ref_diff = ref_log_probs - log_probs
    per_token_kl = torch.exp(log_ref_diff) - log_ref_diff - 1.0

    mask = response_mask.float()
    token_count = mask.sum().clamp(min=1.0)

    if dr_grpo:
        denom = torch.tensor(loss_normalizer, device=log_probs.device, dtype=log_probs.dtype)
    else:
        denom = token_count

    policy_loss = (per_token_policy * mask).sum() / denom
    kl_loss = kl_beta * (per_token_kl * mask).sum() / denom
    loss = policy_loss + kl_loss

    # Diagnostics
    clipped_flag = (ratio > 1.0 + clip_epsilon) | (ratio < 1.0 - clip_epsilon)
    clip_fraction = (clipped_flag.float() * mask).sum() / token_count
    mean_ratio = (ratio * mask).sum() / token_count

    return GRPOLossOutput(
        loss=loss,
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        mean_ratio=mean_ratio.detach(),
        clip_fraction=clip_fraction.detach(),
    )


def sequence_log_probs(
    logits: Tensor,
    labels: Tensor,
    mask: Tensor,
) -> Tensor:
    """
    Per-token log-probs of labels under logits, zeroed outside mask.

    Args:
        logits: (G, T, V)
        labels: (G, T) token ids (same positions as logits predicting next token)
        mask: (G, T) bool — True for response tokens to include

    Returns:
        log_probs: (G, T)
    """
    log_softmax = torch.log_softmax(logits, dim=-1)
    gathered = log_softmax.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return gathered * mask.float()
