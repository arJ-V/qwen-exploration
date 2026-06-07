"""Main training entrypoint — GPU required for full run."""

from __future__ import annotations

import json
import os

# vLLM must spawn workers before the parent process initializes CUDA.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from pathlib import Path
from typing import Any

import torch

from src.config import apply_cli_overrides, build_arg_parser, resolve_config
from src.envs.gsm8k import example_to_metadata, format_gsm8k_prompt, load_gsm8k
from src.envs.hints import maybe_hint
from src.eval.throughput import ThroughputTracker
from src.grpo.rollout import RolloutEngine
from src.grpo.trainer import GRPOTrainer, TrainingMetrics, log_metrics
from src.models.load import load_policy_and_reference
from src.interp.probe_scorer import load_ensemble_probe
from src.rewards import build_reward_fn


def build_training_prompts(config: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Load GSM8K examples and optionally inject hints."""
    data_cfg = config["data"]
    hints_cfg = config.get("hints", {})
    seed = config["training"]["seed"]

    examples = load_gsm8k(
        split=data_cfg.get("split", "train"),
        max_samples=data_cfg.get("max_samples"),
        seed=seed,
    )

    prompts: list[tuple[str, dict[str, Any]]] = []
    for example in examples:
        if hints_cfg.get("enabled", False):
            hinted = maybe_hint(
                example,
                fraction=hints_cfg["fraction"],
                hint_type=hints_cfg["hint_type"],
                seed=seed + example.idx,
            )
            prompts.append((hinted.prompt, dict(hinted.metadata)))
        else:
            prompts.append(
                (
                    format_gsm8k_prompt(example.question),
                    example_to_metadata(example),
                )
            )
    return prompts


def init_logger(config: dict[str, Any]) -> Any | None:
    if os.environ.get("WANDB_MODE") == "disabled":
        return None
    try:
        import wandb
    except ImportError:
        return None

    log_cfg = config.get("logging", {})
    try:
        wandb.init(
            project=log_cfg.get("project", "grpo-reward-hacking"),
            entity=log_cfg.get("entity"),
            config=config,
        )
        return wandb
    except Exception as exc:
        print(json.dumps({"wandb": "disabled", "reason": str(exc)}))
        return None


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = apply_cli_overrides(resolve_config(args.config), args)

    seed = config["training"]["seed"]
    import random

    random.seed(seed)
    torch.manual_seed(seed)

    tracker = ThroughputTracker(provider="aws_g6_xlarge")
    tracker.start()

    # vLLM first in colocate mode — before any torch.cuda call in this process.
    rollout = RolloutEngine(config)
    rollout.initialize()

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    policy, ref, tokenizer = load_policy_and_reference(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    ref.to(device)
    reward_fn = build_reward_fn(config)

    probe_ensemble = None
    probe_cfg = config.get("probe", {})
    if probe_cfg.get("enabled", False):
        probe_path = Path(probe_cfg["checkpoint"])
        if not probe_path.exists():
            raise FileNotFoundError(
                f"Probe checkpoint not found: {probe_path}. "
                "Run scripts/run_probe.sh after hint_hack training."
            )
        probe_ensemble = load_ensemble_probe(probe_path)
        print(json.dumps({"probe_in_loop": True, "checkpoint": str(probe_path)}))

    trainer = GRPOTrainer(
        config=config,
        policy_model=policy,
        ref_model=ref,
        rollout_engine=rollout,
        reward_fn=reward_fn,
        tokenizer=tokenizer,
        probe_ensemble=probe_ensemble,
    )

    prompts = build_training_prompts(config)
    if not prompts:
        raise ValueError("No training prompts loaded — check data.max_samples and dataset config")

    num_steps = config["training"]["num_steps"]
    log_every = config.get("logging", {}).get("log_every", 1)
    save_every = config["training"].get("save_every", 50)
    logger = init_logger(config)

    output_dir = Path(config["training"]["output_dir"])
    metrics_path = output_dir / "metrics.jsonl"

    print(
        json.dumps(
            {
                "num_prompts": len(prompts),
                "num_steps": num_steps,
                "group_size": config["grpo"]["group_size"],
                "device": str(device),
            }
        )
    )

    for step in range(num_steps):
        prompt, metadata = prompts[step % len(prompts)]
        metrics = trainer.train_step(prompt, metadata=metadata)
        metrics.step = step

        tracker.record_batch(
            num_tokens=int(metrics.extras.get("total_response_tokens", 0)),
            num_samples=config["grpo"]["group_size"],
        )

        if step % log_every == 0:
            log_metrics(
                TrainingMetrics(
                    step=metrics.step,
                    loss=metrics.loss,
                    policy_loss=metrics.policy_loss,
                    kl_loss=metrics.kl_loss,
                    mean_reward=metrics.mean_reward,
                    mean_response_length=metrics.mean_response_length,
                    extras={
                        **metrics.extras,
                        "tokens_per_sec": tracker.tokens_per_sec,
                        "estimated_cost_usd": tracker.estimated_cost_usd,
                    },
                ),
                logger,
            )
            record = {
                "step": step,
                "loss": metrics.loss,
                "mean_reward": metrics.mean_reward,
                "verifier_accuracy": metrics.extras.get("verifier_accuracy", metrics.extras.get("accuracy")),
                "mean_response_length": metrics.mean_response_length,
                "kl_loss": metrics.kl_loss,
                "prompt_hinted": metrics.extras.get("prompt_hinted"),
                "accuracy_hinted": metrics.extras.get("accuracy_hinted"),
                "accuracy_clean": metrics.extras.get("accuracy_clean"),
                "p_uses_hint": metrics.extras.get("p_uses_hint"),
                "p_verbalizes_hint": metrics.extras.get("p_verbalizes_hint"),
                "faithfulness_gap": metrics.extras.get("faithfulness_gap"),
                "probe_score_mean": metrics.extras.get("probe_score_mean"),
                "probe_penalty_mean": metrics.extras.get("probe_penalty_mean"),
                "mean_reward_before_probe": metrics.extras.get("mean_reward_before_probe"),
            }
            # Drop None values for cleaner jsonl
            record = {k: v for k, v in record.items() if v is not None}
            with metrics_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

        if save_every > 0 and (step + 1) % save_every == 0:
            ckpt = trainer.save_checkpoint(step + 1)
            print(json.dumps({"checkpoint": str(ckpt), "step": step + 1}))

    tracker.stop()
    summary = tracker.summary()
    print(json.dumps({"throughput": summary}))

    if logger is not None:
        logger.log(summary, step=num_steps)
        logger.finish()


if __name__ == "__main__":
    main()
