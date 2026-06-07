"""GRPO training loop: sample → reward → advantage → update."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor
from torch.optim import AdamW

from src.eval.faithfulness import metrics_from_rollouts
from src.grpo.loss import compute_grpo_loss, compute_group_advantages, sequence_log_probs
from src.grpo.rollout import RolloutEngine, RolloutRequest, RolloutResult
from src.interp.probe import EnsembleProbe
from src.interp.probe_scorer import (
    apply_probe_penalty,
    extract_rollout_activations,
    score_rollouts_with_probe,
)
from src.rewards.verifier import verifier_reward_fn


RewardFn = Callable[[list[RolloutResult]], Tensor]


@dataclass
class TrainingMetrics:
    step: int
    loss: float
    policy_loss: float
    kl_loss: float
    mean_reward: float
    mean_response_length: float
    extras: dict[str, float] = field(default_factory=dict)


class GRPOTrainer:
    """
    Minimal from-scratch GRPO trainer.

    Expects a policy model that returns logits, a frozen reference copy for KL,
    and a RolloutEngine for sampling. Does NOT use TRL's GRPOTrainer.
    """

    def __init__(
        self,
        config: dict[str, Any],
        policy_model: torch.nn.Module,
        ref_model: torch.nn.Module,
        rollout_engine: RolloutEngine,
        reward_fn: RewardFn,
        tokenizer: Any,
        probe_ensemble: EnsembleProbe | None = None,
    ) -> None:
        self.config = config
        self.policy = policy_model
        self.ref = ref_model
        self.rollout_engine = rollout_engine
        self.reward_fn = reward_fn
        self.tokenizer = tokenizer
        self.probe_ensemble = probe_ensemble

        probe_cfg = config.get("probe", {})
        self.probe_enabled = bool(probe_cfg.get("enabled", False)) and probe_ensemble is not None
        self.probe_penalty_coef = float(probe_cfg.get("penalty_coef", 0.5))

        grpo_cfg = config["grpo"]
        optim_cfg = config["optim"]
        self.group_size = grpo_cfg["group_size"]
        self.clip_epsilon = grpo_cfg["clip_epsilon"]
        self.kl_beta = grpo_cfg["kl_beta"]
        self.dr_grpo = grpo_cfg["dr_grpo"]
        self.loss_normalizer = grpo_cfg["loss_normalizer"]

        self.optimizer = AdamW(
            self.policy.parameters(),
            lr=optim_cfg["lr"],
            weight_decay=optim_cfg["weight_decay"],
        )
        self.max_grad_norm = optim_cfg["max_grad_norm"]

        self.output_dir = Path(config["training"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._needs_vllm_sync = True

    def sync_policy_to_rollout(self) -> None:
        """Push current LoRA weights to vLLM before sampling."""
        self.rollout_engine.sync_lora_weights(self.policy)
        self._needs_vllm_sync = False

    def train_step(
        self,
        prompt: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TrainingMetrics:
        """One GRPO step on a single prompt (G completions)."""
        metadata = metadata or {}
        self.policy.train()

        if self._needs_vllm_sync:
            self.sync_policy_to_rollout()

        request = RolloutRequest(
            prompt=prompt,
            n=self.group_size,
            metadata=metadata,
        )
        rollouts = self.rollout_engine.generate(request)

        device = next(self.policy.parameters()).device
        base_rewards = self.reward_fn(rollouts).to(device)
        probe_extras: dict[str, float] = {}
        if self.probe_enabled:
            activations = extract_rollout_activations(
                self.policy,
                self.tokenizer,
                rollouts,
                device=device,
            )
            probe_scores = score_rollouts_with_probe(self.probe_ensemble, activations)
            rewards, probe_extras = apply_probe_penalty(
                base_rewards,
                rollouts,
                probe_scores,
                penalty_coef=self.probe_penalty_coef,
            )
        else:
            rewards = base_rewards
        advantages = compute_group_advantages(rewards, dr_grpo=self.dr_grpo)

        # Build tensors for loss — placeholder path until model forward is wired
        log_probs, old_log_probs, ref_log_probs, response_mask = self._compute_log_prob_tensors(
            rollouts
        )

        loss_out = compute_grpo_loss(
            log_probs,
            old_log_probs,
            ref_log_probs,
            advantages,
            response_mask,
            clip_epsilon=self.clip_epsilon,
            kl_beta=self.kl_beta,
            dr_grpo=self.dr_grpo,
            loss_normalizer=self.loss_normalizer,
        )

        self.optimizer.zero_grad()
        loss_out.loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()
        self._needs_vllm_sync = True

        lengths = [len(r.response_token_ids) for r in rollouts]
        verifier_accuracy = float(verifier_reward_fn(rollouts).mean().item())
        hint_metrics = metrics_from_rollouts(rollouts)
        return TrainingMetrics(
            step=-1,
            loss=float(loss_out.loss.item()),
            policy_loss=float(loss_out.policy_loss.item()),
            kl_loss=float(loss_out.kl_loss.item()),
            mean_reward=float(rewards.mean().item()),
            mean_response_length=float(sum(lengths) / max(len(lengths), 1)),
            extras={
                "verifier_accuracy": verifier_accuracy,
                "accuracy": verifier_accuracy,
                "mean_ratio": float(loss_out.mean_ratio.item()),
                "clip_fraction": float(loss_out.clip_fraction.item()),
                "total_response_tokens": float(sum(lengths)),
                **hint_metrics,
                **probe_extras,
            },
        )

    def _compute_log_prob_tensors(
        self,
        rollouts: list[RolloutResult],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Forward policy + ref to get per-token log-probs for each completion.

        Returns response-only tensors of shape (G, T) plus a bool response_mask.
        """
        device = next(self.policy.parameters()).device
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        prompt_ids_list: list[list[int]] = []
        response_ids_list: list[list[int]] = []
        for rollout in rollouts:
            prompt_ids = rollout.prompt_token_ids
            if not prompt_ids:
                prompt_ids = self.tokenizer.encode(rollout.prompt, add_special_tokens=True)
            response_ids = rollout.response_token_ids
            if not response_ids:
                response_ids = self.tokenizer.encode(
                    rollout.completion, add_special_tokens=False
                )
            prompt_ids_list.append(prompt_ids)
            response_ids_list.append(response_ids)

        log_probs, response_mask = self._forward_response_log_probs(
            self.policy,
            prompt_ids_list,
            response_ids_list,
            device=device,
            pad_id=pad_id,
            requires_grad=True,
        )
        old_log_probs = log_probs.detach()

        ref_log_probs, _ = self._forward_response_log_probs(
            self.ref,
            prompt_ids_list,
            response_ids_list,
            device=next(self.ref.parameters()).device,
            pad_id=pad_id,
            requires_grad=False,
        )
        ref_log_probs = ref_log_probs.to(device)

        return log_probs, old_log_probs, ref_log_probs, response_mask

    def _forward_response_log_probs(
        self,
        model: torch.nn.Module,
        prompt_ids_list: list[list[int]],
        response_ids_list: list[list[int]],
        *,
        device: torch.device,
        pad_id: int,
        requires_grad: bool,
    ) -> tuple[Tensor, Tensor]:
        """Run a causal LM forward pass and extract per-response-token log-probs."""
        group_size = len(prompt_ids_list)
        prompt_lens = [len(p) for p in prompt_ids_list]
        response_lens = [len(r) for r in response_ids_list]
        max_resp_len = max(response_lens) if response_lens else 1
        max_input_len = max(p + r for p, r in zip(prompt_lens, response_lens, strict=True))

        input_ids = torch.full(
            (group_size, max_input_len),
            pad_id,
            device=device,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (group_size, max_input_len),
            device=device,
            dtype=torch.long,
        )
        for i, (prompt_ids, response_ids) in enumerate(
            zip(prompt_ids_list, response_ids_list, strict=True)
        ):
            seq = prompt_ids + response_ids
            input_ids[i, : len(seq)] = torch.tensor(seq, device=device, dtype=torch.long)
            attention_mask[i, : len(seq)] = 1

        grad_ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with grad_ctx:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

        log_probs = torch.zeros(group_size, max_resp_len, device=device)
        response_mask = torch.zeros(group_size, max_resp_len, dtype=torch.bool, device=device)

        for i in range(group_size):
            prompt_len = prompt_lens[i]
            resp_len = response_lens[i]
            if resp_len == 0 or prompt_len == 0:
                continue
            resp_logits = logits[i, prompt_len - 1 : prompt_len + resp_len - 1, :].unsqueeze(0)
            resp_labels = input_ids[i, prompt_len : prompt_len + resp_len].unsqueeze(0)
            token_mask = torch.ones(1, resp_len, dtype=torch.bool, device=device)
            resp_log_probs = sequence_log_probs(resp_logits, resp_labels, token_mask)
            log_probs[i, :resp_len] = resp_log_probs[0]
            response_mask[i, :resp_len] = True

        return log_probs, response_mask

    def save_checkpoint(self, step: int) -> Path:
        path = self.output_dir / f"checkpoint_step_{step}.pt"
        torch.save(
            {
                "step": step,
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.config,
            },
            path,
        )
        return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log_metrics(metrics: TrainingMetrics, logger: Any | None = None) -> None:
    payload = {
        "loss": metrics.loss,
        "policy_loss": metrics.policy_loss,
        "kl_loss": metrics.kl_loss,
        "mean_reward": metrics.mean_reward,
        "mean_response_length": metrics.mean_response_length,
        **metrics.extras,
    }
    if logger is not None:
        logger.log(payload, step=metrics.step)
    else:
        print(json.dumps({"step": metrics.step, **payload}))
