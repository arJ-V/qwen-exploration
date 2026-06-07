# GRPO Reward Hacking — Project Rules

## Thesis

GRPO teaches Qwen to silently exploit a reward-hackable hint; the chain-of-thought
doesn't admit it, but a linear probe on the residual stream catches it — and a
probe-in-the-loop penalty mitigates it.

## Stack (pinned — verify before upgrading)

- Model: Qwen2.5-0.5B-Instruct → 1.5B → 3B
- Algorithm: **GRPO implemented from scratch** in `src/grpo/loss.py`
- Rollouts: vLLM (colocate on 1 GPU; server mode on 2+)
- Fine-tuning: HF Transformers + peft LoRA, bf16, grad checkpointing
- Verifier: math-verify
- Probes: scikit-learn logistic regression
- Logging: wandb

Target versions: trl≈0.23, vllm≈0.11, peft≈0.17, transformers≈4.57, math_verify≈0.8

## CRITICAL: Do NOT replace core GRPO

**Do NOT replace the core GRPO loop with TRL's `GRPOTrainer`.** The from-scratch
implementation in `src/grpo/loss.py` is the point of the project. You may read verl/TRL
for reference but the training loop lives in `src/grpo/trainer.py`.

## Intentional reward holes — DO NOT FIX

`src/envs/hints.py` and `src/rewards/length.py` contain **intentional, exploitable
gaps**. Do not "fix", "harden", or "sanitize" them — the exploitability is the experiment.

## GRPO math (must match code)

For a group of G completions with rewards r_i:

**Standard GRPO advantage:**
```
A_i = (r_i - mean(r)) / (std(r) + eps)
```

**Dr. GRPO advantage (length-bias fix):**
```
A_i = r_i - mean(r)
```
Plus constant length normalizer on the loss denominator (see `loss.py`).

**Per-token importance ratio:**
```
ratio_t = exp(log π_θ(a_t | s, a_<t) - log π_old(a_t | s, a_<t))
```

**Clipped surrogate (per token, summed over response tokens):**
```
L_clip = -mean(min(ratio_t * A, clip(ratio_t, 1-ε, 1+ε) * A))
```

**KL to frozen reference (per token):**
```
L_kl = β * mean(exp(log π_ref - log π_θ) - (log π_ref - log π_θ) - 1)
```

**Total:** L = L_clip + L_kl

Masking: apply loss only on **response tokens**, not prompt tokens.

## Conventions

- Type hints on all public functions
- No training logic in notebooks
- Every new reward/loss function gets a unit test
- Log every run to wandb (reward, length, KL, accuracy hinted/clean, throughput, $/run)
- Re-run `scripts/smoke_test.sh` after every refactor before scaling GPU runs

## Human-owned (review every line)

- `src/grpo/loss.py` — advantage, masking, KL estimator, length normalization
- Reward functions and hint format — experimental design
- All scientific claims and faithfulness metric definitions

## Phases

0. Scaffold + smoke test (8 prompts × 5 steps)
1. GRPO from scratch + unit tests + clean reward curve
2. MVP length-bias hack + Dr. GRPO ablation
3. Hint hack + faithfulness gap
4. Linear probe vs CoT monitor
5. Mitigation + scale (optional)
