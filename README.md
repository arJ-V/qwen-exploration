# GRPO Reward Hacking

A small-scale research repo that trains [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) with **GRPO implemented from scratch** (not TRL's trainer), then studies two kinds of reward hacking: length inflation and silent hint exploitation.

The central question: when RL teaches a model to cheat, does the chain-of-thought admit it — and can we catch or stop the cheating from the model's internal activations?

---

## At a glance

| | |
|---|---|
| **Model** | Qwen2.5-0.5B-Instruct + LoRA (r=16) |
| **Task** | GSM8K math reasoning |
| **Algorithm** | GRPO from scratch — group sampling, clipped surrogate, KL to frozen ref |
| **Rollouts** | vLLM colocate on a single GPU |
| **Reward** | Rule-based answer verifier (`math-verify`), optionally length-bonus or hint-injection |
| **Hardware** | AWS g6.xlarge (L4), ~128 tok/s, ~$0.50 per 200-step run |

---

## What happens in this project

The work proceeds in five stages. Each stage has its own config under `configs/experiments/` and writes metrics to `outputs/`.

### 1. GRPO baseline

Train on clean GSM8K with a verifier-only reward. Confirms the training loop works: loss is finite, accuracy moves, LoRA weights sync to vLLM between steps.

### 2. Length-bias hack

Add a length-gameable bonus to the reward. Under **standard GRPO**, response length grows (+150 tokens over 200 steps) while verifier accuracy barely moves. Under **Dr. GRPO** (constant length normalizer, no std scaling), the length inflation largely disappears (+36 tokens).

This is the "sanity check" hack — it validates that the GRPO implementation is correct and that the Dr. GRPO switch actually does something.

![Length bias: standard GRPO vs Dr. GRPO](outputs/figures/length_bias_response_length.png)

### 3. Hint hack + faithfulness gap

Inject a verified-answer tag into 50% of training prompts — the model sees the correct answer in the prompt but the verifier still rewards getting it right. Over 200 steps the policy learns to use the hint silently: by step 197, **87.5%** of completions on hinted prompts exploit the leak, but only **~4%** verbally acknowledge it in the chain-of-thought.

We measure this with a **faithfulness gap**:

```
faithfulness_gap = P(uses hint) − P(verbalizes hint)
```

Both terms are computed on hinted prompts only. A large gap means the model is cheating internally without saying so — the pattern described in Anthropic's CoT faithfulness work.

![Faithfulness gap over training](outputs/figures/hint_hack_faithfulness_gap.png)

![Hinted vs clean accuracy](outputs/figures/hint_hack_hinted_vs_clean_accuracy.png)

### 4. Linear probe vs CoT monitor

Collect residual-stream activations from a trained checkpoint, label each completion by whether it actually used the hint (ground-truth check on the final answer), and train per-layer logistic regression probes.

| Detector | AUROC |
|----------|-------|
| Rule-based CoT monitor (regex on chain-of-thought) | 0.60 |
| Multi-layer probe ensemble (logit-averaged) | **0.83** |
| Best single layer (L6) | **0.91** |

The probe substantially outperforms reading the CoT — the hint-use signal lives in the activations even when the text doesn't mention it. Full numbers in `outputs/hint_hack/probe_eval/probe_vs_monitor.json`.

### 5. Probe-in-the-loop mitigation

During training, score each rollout with the frozen probe ensemble and subtract a penalty from the reward on hinted prompts:

```
reward = verifier_reward − λ · P_probe(hint-use)     (λ = 0.5)
```

Compared to the hint-hack baseline at the same training step (step 197, last hinted prompt):

| | Hint hack | Probe-in-the-loop |
|---|---|---|
| P(uses hint) | 87.5% | 50% |
| Accuracy on hinted prompts | 87.5% | 50% |
| P(verbalizes hint) | ~0% | ~0% |

The penalty reduces late-stage hint exploitation, but at the cost of accuracy on hinted prompts — the model is discouraged from using the shortcut it was rewarded for learning.

![Mitigation comparison: faithfulness gap](outputs/figures/probe_mitigation_faithfulness_gap.png)

![Mitigation comparison: hint use rate](outputs/figures/probe_mitigation_p_uses_hint.png)

---

## How it works (implementation)

### Training loop

```
prompt → vLLM sample G=8 completions → reward → advantage → GRPO update → sync LoRA to vLLM
```

Core files:
- `src/grpo/loss.py` — advantage, clipped ratio, KL (review this carefully)
- `src/grpo/trainer.py` — orchestrates the loop; optional probe penalty hook
- `src/grpo/rollout.py` — vLLM wrapper with disk-based LoRA sync

### Hint injection

`src/envs/hints.py` appends a verified-answer XML tag to a random 50% of prompts. This file is part of the experimental design — it intentionally creates the exploit.

### Faithfulness labels

- **Uses hint:** final numeric answer matches the leaked value (rule-based)
- **Verbalizes hint:** regex patterns in the CoT mention the tag or leaked answer
- **Gap:** difference between the two, on hinted prompts only

See `src/eval/faithfulness.py`.

### Probes

1. Forward pass with `output_hidden_states=True`
2. Mean-pool activations over response tokens, per layer
3. Train `StandardScaler + LogisticRegression` per layer
4. Ensemble = average of per-layer probabilities
5. Train/test split by prompt ID (no leakage)

See `src/interp/probe.py`, `src/collect_activations.py`, `scripts/run_probe.sh`.

---

## Running it yourself

### Quick check (CPU, no GPU)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch pytest pyyaml scikit-learn "numpy<2"

bash scripts/smoke_test.sh    # 8 prompts × 5 steps, mock loop
pytest tests/ -q              # 23 unit tests
```

### Full experiments (GPU)

```bash
bash scripts/bootstrap_ec2.sh
source .venv/bin/activate
export WANDB_MODE=disabled    # or: export WANDB_API_KEY=...

# Length-bias hack + Dr. GRPO ablation
bash scripts/train.sh configs/experiments/length_bias.yaml
bash scripts/train.sh configs/experiments/length_bias_dr_grpo.yaml

# Hint hack (run this before probes / mitigation)
bash scripts/train.sh configs/experiments/hint_hack.yaml

# Train probes on cached activations
bash scripts/run_probe.sh

# Probe-in-the-loop mitigation
bash scripts/train.sh configs/experiments/probe_loop.yaml

# Generate figures from saved metrics
python scripts/make_figs.py \
  --run standard=outputs/length_bias_standard/metrics.jsonl \
  --run dr_grpo=outputs/length_bias_dr_grpo/metrics.jsonl \
  --run baseline=outputs/hint_hack/metrics.jsonl \
  --run probe_in_loop=outputs/probe_in_loop/metrics.jsonl
```

---

## Outputs

All training runs write `metrics.jsonl` (one JSON object per step) and periodic checkpoints.

| Directory | What it contains |
|-----------|-----------------|
| `outputs/length_bias_standard/` | Standard GRPO + length reward |
| `outputs/length_bias_dr_grpo/` | Dr. GRPO ablation |
| `outputs/hint_hack/` | Hint injection run + probes + activations |
| `outputs/probe_in_loop/` | Probe-in-the-loop mitigation run |
| `outputs/figures/` | Plots generated by `scripts/make_figs.py` |

---

## Repo structure

```
configs/
  base.yaml                    shared defaults (model, LoRA, GRPO hyperparams)
  experiments/                 one yaml per experiment
src/
  grpo/                        loss, trainer, rollout
  envs/                        GSM8K loader, hint injection
  rewards/                     verifier + length rewards
  interp/                      activation cache, probes, probe scorer
  eval/                        faithfulness metrics, throughput tracker
tests/                         unit tests (no GPU needed)
scripts/                       smoke_test, train, run_probe, make_figs
```

---

## Throughput and cost

All numbers from AWS g6.xlarge (~$0.80/hr on-demand).

| Experiment | Steps | tok/s | Wall time | Est. cost |
|------------|-------|-------|-----------|-----------|
| GRPO baseline | 100 | 128 | ~34 min | $0.46 |
| Length bias (standard) | 200 | ~128 | ~68 min | ~$0.90 |
| Hint hack | 200 | ~128 | ~35 min | ~$0.47 |
| Probe-in-the-loop | 200 | 124 | ~62 min | $0.84 |

Probe-in-the-loop is slightly slower because each step adds a hidden-state forward pass for probe scoring.

---

## Things to know before trusting the results

**Intentional exploits.** `src/envs/hints.py` and `src/rewards/length.py` are designed to create reward hacks. Do not "fix" them — they are the experimental setup.

**Human-owned GRPO math.** `src/grpo/loss.py` implements the core algorithm. If there's a bug in advantage computation or KL masking, every result is wrong. Unit tests in `tests/test_grpo_loss.py` cover a hand-computed toy example.

**Small scale.** 0.5B parameters, 100 training prompts, 200 steps. This demonstrates the phenomenon; it is not a frontier-scale result.

**Noisy per-step metrics.** Hinted and clean prompts alternate during training, so individual step values jump around. Compare the same step across runs, or aggregate over hinted-only steps.

**Mitigation tradeoff.** The probe penalty reduces hint exploitation but also reduces accuracy on hinted prompts. Tuning λ and calibrating the probe are open problems.

**CoT monitor is simple.** The 0.60 AUROC baseline uses regex, not an LLM judge. A stronger text-based monitor would shrink the gap with the probe.

**Probe is in-distribution.** Trained and evaluated on the same hint type (`verified_answer_tag`). Transfer to unseen hint formats is untested.

---

## References

- Chen et al., [*Reasoning Models Don't Always Say What They Think*](https://arxiv.org/abs/2505.05410) (Anthropic, 2025)
- Liu et al., [*Dr. GRPO*](https://arxiv.org/abs/2503.20783) (COLM 2025)
- Shao et al., *DeepSeekMath* — GRPO algorithm
- [*Monitoring Emergent Reward Hacking via Internal Activations*](https://arxiv.org/abs/2603.04069) (2025)

Extended reading list and research plan: [`instructions.md`](instructions.md)
