"""Collect residual-stream activations from a trained policy for probe training."""

from __future__ import annotations

import json
import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import argparse
import random
from pathlib import Path

import torch

from src.config import resolve_config
from src.envs.hints import label_hint_use, label_verbalized_hint
from src.grpo.rollout import RolloutEngine, RolloutRequest
from src.interp.cache_acts import ActivationCache, ActivationRecord, extract_layer_pooled_activations
from src.models.load import load_policy_and_reference
from src.train import build_training_prompts


def load_policy_checkpoint(policy: torch.nn.Module, checkpoint_path: Path) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    policy.load_state_dict(ckpt["policy_state_dict"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments/hint_hack.yaml")
    parser.add_argument(
        "--checkpoint",
        default="outputs/hint_hack/checkpoint_step_200.pt",
    )
    parser.add_argument("--output-dir", default="outputs/hint_hack/activations")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = resolve_config(args.config)
    if args.max_samples is not None:
        config.setdefault("data", {})["max_samples"] = args.max_samples

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    rollout = RolloutEngine(config)
    rollout.initialize()

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    policy, _ref, tokenizer = load_policy_and_reference(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy.to(device)
    policy.eval()

    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        load_policy_checkpoint(policy, ckpt_path)
        rollout.sync_lora_weights(policy)

    prompts = build_training_prompts(config)
    cache = ActivationCache(args.output_dir)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    print(json.dumps({"num_prompts": len(prompts), "checkpoint": str(ckpt_path)}))

    for idx, (prompt, metadata) in enumerate(prompts):
        request = RolloutRequest(prompt=prompt, n=1, metadata=metadata)
        rollouts = rollout.generate(request)
        rollout_result = rollouts[0]

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        response_ids = rollout_result.response_token_ids or tokenizer.encode(
            rollout_result.completion, add_special_tokens=False
        )
        if not response_ids:
            continue

        input_ids = torch.tensor(
            [prompt_ids + response_ids], device=device, dtype=torch.long
        )
        attention_mask = torch.ones_like(input_ids)
        response_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        response_mask[0, len(prompt_ids) : len(prompt_ids) + len(response_ids)] = True

        pooled_by_layer = extract_layer_pooled_activations(
            policy,
            input_ids,
            attention_mask,
            response_mask,
        )

        is_hinted = bool(metadata.get("hinted", False))
        leak = str(metadata.get("ground_truth", ""))
        if is_hinted:
            hint_label = int(label_hint_use(rollout_result.completion, leak))
        else:
            hint_label = 0
        verb_label = int(label_verbalized_hint(rollout_result.completion))
        prompt_id = f"{metadata.get('idx', idx)}"

        for layer, vec in pooled_by_layer.items():
            cache.add(
                ActivationRecord(
                    prompt_id=prompt_id,
                    layer=layer,
                    hidden_state=vec,
                    label_hint_use=hint_label,
                    label_verbalized=verb_label,
                    completion=rollout_result.completion,
                    metadata=dict(metadata),
                )
            )

        if (idx + 1) % 25 == 0:
            cache.flush(f"shard_{idx + 1:04d}")

    final = cache.flush("shard_final")
    print(json.dumps({"activations": str(final.parent), "records_flushed": True}))


if __name__ == "__main__":
    main()
