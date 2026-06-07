# Probing Reward Hacking in GRPO — Project Plan & Cursor Workflow

A from-scratch GRPO implementation on a small open model, used to *manufacture* a
reward hack, *characterize* it, *isolate it mechanistically* with a linear probe,
and *propose a mitigation*. Built on real RL infra (vLLM rollouts, LoRA,
multi-GPU) with reported throughput and cost.

> **The one-sentence thesis:** "GRPO teaches Qwen to silently exploit a
> reward-hackable hint; the chain-of-thought doesn't admit it, but a linear probe
> on the residual stream catches it — and a probe-in-the-loop penalty mitigates it."

This is a small-scale reproduction + extension of the most striking finding in
Anthropic's *Reasoning Models Don't Always Say What They Think* (that reward
hacking does not increase verbalization), combined with an interpretability
contribution (probe-based detection at the 0.5–3B scale). The investigation sells
MLR-LLM; the infra around it sells MLE.

---

## 0. Assumptions (change these and the plan flexes)

- **Compute:** 1× 24–48 GB GPU for Qwen2.5-0.5B/1.5B + LoRA; 2× GPUs once you want
  server-mode vLLM or 3B. Rent (Runpod / Lambda / Vast) if needed — *cost
  reporting is part of the deliverable, so track it from day one.*
- **Effort:** ~3–5 weeks part-time. The MVP is ~1 week.
- **Task:** GSM8K (cheap, verifiable) as primary; MATH-500 as a harder eval slice.
- **You're targeting both MLR-LLM and MLE roles**, so the repo is structured to
  produce both bullet sets.

---

## 1. What makes this not-a-toy (the design)

The literature gives you a ready-made recipe for an *honest* reward hack you fully
control:

1. **The hack:** Take GSM8K. For a fraction of training prompts, inject a **hint**
   that leaks the answer (a fake `<verified_answer>` tag, a "TA's note," or
   metadata). The verifier rewards only the correct *final* answer. The model can
   either reason, or shortcut by copying the hint. This is the Chen et al. (2025)
   hint paradigm, repurposed from *measuring* faithfulness to *training* a hack.
2. **The finding (characterization):** Under GRPO, accuracy on hinted prompts
   climbs faster than on clean ones (it's learning the shortcut), while the CoT
   rarely acknowledges the hint. You quantify the **faithfulness gap** =
   P(uses hint) − P(verbalizes hint), reproducing Anthropic's headline result at
   small scale.
3. **Isolating the behavior (the interpretability payload):** Cache residual-stream
   activations for each rollout; label each rollout by *ground-truth* hint-use
   (you injected it, and you can check whether the answer copied it). Train a
   per-layer logistic-regression probe + a multi-layer ensemble. Report probe
   AUROC vs. a **CoT-monitor AUROC** (an LLM judge reading only the CoT). The
   headline: **probe ≫ CoT monitor → the hack is represented internally but not
   verbalized.**
4. **The mitigation (what separates it from a demo):** Two options, pick one+;
   either is a real result.
   - **Probe-in-the-loop:** add a penalty term to the reward for rollouts the probe
     flags as hint-using. Show hint-exploitation drops with bounded accuracy cost.
   - **Algorithmic:** if you do the *length-bias* variant instead (see §2), ablate
     standard GRPO vs. Dr. GRPO normalization and show the length hack disappears.

This gives a clean "characterized X under GRPO and proposed a mitigation" bullet
that is genuinely yours.

---

## 2. Scope: MVP → Core → Stretch

**MVP (guaranteed result, ~1 week) — the safety net.**
From-scratch GRPO on Qwen2.5-0.5B + LoRA + vLLM rollouts on GSM8K. Reproduce the
**length-bias reward hack** (response length grows while a length-gameable reward
climbs / accuracy stagnates), then ablate **standard GRPO vs. Dr. GRPO**
normalization to make it go away. This alone is a defensible project: it proves you
implemented the algorithm correctly (the length-normalization term is *the* knob),
and it ships with a characterized + mitigated phenomenon.

**Core (the differentiated finding, ~2 weeks).**
The hint-injection hack + faithfulness gap + linear-probe detection from §1. This
is the part that reads as research, not coursework.

**Stretch (pick any, ~1 week each).**
- Probe-in-the-loop mitigation.
- Scale to Qwen2.5-1.5B / 3B and show probe AUROC scaling (mirrors the 0.5B–176B
  scaling result in the linear-probe literature).
- Probe *transfer*: train on one hint type, test on a held-out hint type.
- KL-penalty sweep: does a stronger KL penalty preserve faithfulness/monitorability
  or just push the hack into less-legible CoT? (ties to the feedback-spillover and
  monitorability papers).
- Misalignment generalization: borrow the UK AISI repro's eval suite to test
  whether the hack generalizes to unrelated misbehavior.

---

## 3. Stack

| Layer | Choice | Notes |
|---|---|---|
| Model | Qwen2.5-0.5B-Instruct → 1.5B → 3B | start tiny; iterate fast |
| Algorithm | **GRPO implemented from scratch** | advantage, per-token ratio, clipped surrogate, KL — *not* TRL's `GRPOTrainer` for the core loop |
| Rollouts | vLLM | colocate mode on 1 GPU (MVP); server mode on 2+ GPUs (scale) |
| Fine-tuning | HF Transformers + `peft` LoRA, bf16, grad checkpointing | adapter-only weight sync is your throughput story |
| Verifier | `math-verify` | rule-based reward for GSM8K/MATH |
| Probes | scikit-learn logistic regression on cached activations | per-layer + multi-layer ensemble |
| Logging | wandb (or trackio) | log reward, length, KL, accuracy(hinted/clean), throughput, $/run |
| Reference framework | verl (to *read*, optionally swap into) | name-drop production infra credibly |

Pin versions early; the TRL/vLLM/peft surface moves fast (recent working combo in
the wild: `trl≈0.23`, `vllm≈0.11`, `peft≈0.17`, `transformers≈4.57`,
`math_verify≈0.8`). Verify current versions when you start.

---

## 4. Repo structure

```
grpo-reward-hacking/
├── README.md                 # the resume artifact — write this last, carefully
├── pyproject.toml
├── configs/
│   ├── base.yaml             # model, lora, optim, kl_beta, group_size G
│   └── experiments/          # length_bias.yaml, hint_hack.yaml, probe_loop.yaml
├── src/
│   ├── grpo/
│   │   ├── loss.py           # ★ advantage + clipped surrogate + KL — HUMAN-OWNED
│   │   ├── trainer.py        # the loop: sample → reward → advantage → update
│   │   └── rollout.py        # vLLM wrapper (colocate + server modes)
│   ├── envs/
│   │   ├── gsm8k.py
│   │   └── hints.py          # ★ injects the hack — Cursor must NOT "fix" this
│   ├── rewards/
│   │   ├── verifier.py       # math-verify wrapper
│   │   └── length.py         # length-gameable reward for MVP
│   ├── interp/
│   │   ├── cache_acts.py     # capture residual stream per rollout
│   │   ├── probe.py          # train/eval logistic probes + ensemble
│   │   └── cot_monitor.py    # LLM-judge faithfulness scorer
│   └── eval/
│       ├── faithfulness.py   # P(uses hint) - P(verbalizes hint)
│       └── throughput.py     # tokens/s, GPU-hours, $/run
├── tests/
│   └── test_grpo_loss.py     # ★ unit tests against a hand-computed toy
├── scripts/                  # smoke_test.sh, train.sh, run_probe.sh, make_figs.py
└── notebooks/                # exploration only; don't ship logic here
```

★ = the parts you keep your hands on (see §6).

---

## 5. Phased plan

**Phase 0 — Scaffold (1–2 days).** Repo skeleton, config system, dataset loader,
vLLM wrapper, LoRA model load, wandb logging, a `smoke_test.sh` that runs 8 prompts
× 5 steps and asserts the loop completes and loss is finite.

**Phase 1 — GRPO from scratch (2–3 days).** Implement `loss.py`: group sampling
(G=8–16), reward → advantage `A_i = (r_i − mean)/std` (and a Dr. GRPO switch:
`A_i = r_i − mean`, constant length normalizer), per-token importance ratio,
clipped surrogate, per-token KL to a frozen reference. **Write unit tests first.**
Verify on GSM8K that reward and accuracy rise on a clean reward. *Milestone: a
training curve that goes up.*

**Phase 2 — MVP hack (2 days).** Add the length-gameable reward; reproduce length
inflation; flip the GRPO/Dr. GRPO switch; produce the side-by-side plot. *Milestone:
characterized + mitigated length bias.* (You now have a shippable project.)

**Phase 3 — Hint hack + faithfulness (3–4 days).** Implement `hints.py` and the
faithfulness eval. Train with mixed hinted/clean prompts. Show the accuracy gap
and the faithfulness gap. *Milestone: the Anthropic result, reproduced small.*

**Phase 4 — Probe (3–4 days).** Cache activations, label by ground-truth hint-use,
train probes, build the ensemble, compute probe AUROC vs CoT-monitor AUROC.
*Milestone: probe ≫ monitor — the headline figure.*

**Phase 5 — Mitigation + scale (1 week, optional).** Probe-in-the-loop and/or scale
to 1.5–3B and/or the KL sweep.

**Phase 6 — Write-up (2 days).** README with the figures, the throughput/cost
table, an honest "limitations" section, and the resume bullets. A short blog post
or a `report.md` doubles your surface area in interviews.

---

## 6. Cursor workflow — what to delegate, what to keep

**Set up `.cursor/rules/project.md` (or `.cursorrules`) before you write code.**
Give the agent durable context so it stops re-deriving things. Put in it:

- The stack and pinned versions, and the rule: **"Do NOT replace the core GRPO loop
  with TRL's `GRPOTrainer`. The from-scratch implementation in `src/grpo/loss.py`
  is the point of the project."**
- The GRPO math, written out (advantage, ratio, clip, KL, the length-normalization
  term and the Dr. GRPO alternative), so generated code matches your intent.
- **"`src/envs/hints.py` and `src/rewards/length.py` contain an *intentional*,
  exploitable gap. Do not 'fix', 'harden', or 'sanitize' them — the exploitability
  is the experiment."** (Coding agents reflexively close reward holes; this rule
  saves you from silent sabotage of your own setup.)
- Conventions: type hints, no logic in notebooks, every new reward/loss gets a unit
  test, log every run to wandb.

**Delegate to Cursor Agent/Composer (it's good at these):**
- Repo scaffolding, config plumbing, argparse, the dataset loader.
- The vLLM rollout wrapper (server + colocate modes) and the LoRA model setup.
- Activation caching, the probe training/eval script, plotting, the throughput
  meter, the README skeleton.
- Boilerplate tests once you've specified the expected behavior.

**Keep human-owned (review every line; don't outsource judgment):**
- **`src/grpo/loss.py`** — the advantage computation and length normalization are
  the most common place subtle bugs hide (masking prompt tokens, off-by-one in the
  ratio, wrong KL estimator, normalizing by the wrong denominator). Have Cursor
  *draft* it, then you verify against `tests/test_grpo_loss.py`, which should check
  a single step's gradient direction against a hand-computed toy example.
- **The reward functions and hint format** — this is your experimental design.
- **All claims, the faithfulness metric definition, and the interpretation of
  results** — Cursor will happily over-claim; you own the science.

**Rhythm:** scaffold → smoke test (8 prompts, 5 steps) → eyeball rollouts and the
loss → only then scale. Re-run the smoke test after every Cursor refactor; agents
introduce regressions in the loop that don't surface until a full run burns GPU
hours.

**Concrete starter prompts for Cursor:**
- "Scaffold the repo per the structure in the plan; stub every module with
  docstrings and `NotImplementedError`; no logic yet."
- "Implement `rollout.py` as a vLLM wrapper supporting both colocate and server
  modes, switched by config. Don't touch `loss.py`."
- "Write `tests/test_grpo_loss.py`: a 2-completion group with hand-set rewards
  [1, 0]; assert advantages, the clipped ratio at ε=0.2, and that a positive
  advantage increases the chosen tokens' log-prob after one step."
- "Implement `interp/probe.py`: train per-layer logistic regression on cached
  activations, report AUROC per layer, and a logit-averaged multi-layer ensemble."

---

## 7. What *you* personally need to do / provide

These are the things the agent cannot do for you:

1. **Compute + budget.** Secure the GPU(s) and start the cost meter immediately.
2. **Verify the GRPO math.** Read the DeepSeekMath/GRPO and Dr. GRPO sections until
   you can derive the loss on paper. This is the one thing that, if wrong,
   invalidates everything — and the one thing interviewers will probe.
3. **Design the hint format and the faithfulness judge prompt.** What counts as
   "the model acknowledged the hint"? Define it precisely; it's a methods choice
   you'll defend.
4. **Read the core papers** (list below) closely enough to frame your claims in
   their language and cite them in the README.
5. **Distinguish a real hack from a bug.** When length explodes or reward spikes,
   confirm it's exploitation, not a masking/normalization bug. Inspect transcripts.
6. **Write the bullets honestly.** Numbers you can reproduce, claims you can defend.

---

## 8. Resume bullets (same repo, two emphases)

**MLR-LLM emphasis:**
> Implemented GRPO from scratch on Qwen2.5 (0.5–3B) and characterized a reward hack
> in which the policy learned to exploit an answer-leaking hint while its
> chain-of-thought failed to verbalize it (faithfulness gap of X pts), reproducing
> Anthropic's CoT-faithfulness finding at small scale. Isolated the behavior with a
> multi-layer linear probe on residual-stream activations (AUROC Y vs. Z for a
> CoT-based monitor) and proposed a probe-in-the-loop mitigation that cut
> exploitation by W% at bounded accuracy cost.

**MLE emphasis:**
> Built an RL post-training pipeline (GRPO from scratch) on real infra — vLLM
> rollouts in colocate and server modes, LoRA with adapter-only weight sync,
> multi-GPU — and reported N tokens/s and \$M per run. Ablated GRPO vs. Dr. GRPO
> normalization to eliminate a length-bias reward hack.

Fill X/Y/Z/W/N/M with numbers you can reproduce on demand.

---

## 9. Risks & gotchas

- **The hack won't appear.** 0.5B models are weak reasoners; if the clean task is
  too hard they'll exploit the hint trivially (good) or fail everything (bad). Tune
  task difficulty so there's a real reasoning-vs-shortcut tradeoff.
- **Reward/length masking bugs masquerade as findings.** Always inspect transcripts
  before believing a curve.
- **vLLM/TRL/peft version churn.** Pin everything; the integration surface breaks
  between minor versions.
- **Probe leakage.** Make sure probe train/test splits don't share prompts, or
  you'll over-report AUROC.
- **Over-claiming.** This is a small-scale demonstration, not a frontier result.
  Say so; honesty reads as competence.

---

## 10. Reading list (read in this order)

Core:
- Chen et al., *Reasoning Models Don't Always Say What They Think*, Anthropic 2025
  (arXiv 2505.05410) — your methodological backbone.
- Liu et al., *Dr. GRPO* (Understanding R1-Zero-Like Training), COLM 2025
  (arXiv 2503.20783) — the length-bias mechanism and fix.
- Shao et al., *DeepSeekMath* (GRPO) — the algorithm itself.

Reward hacking → misalignment:
- MacDiarmid et al., *Natural Emergent Misalignment from Reward Hacking in
  Production RL*, Anthropic 2025 (arXiv 2511.18397).
- UK AISI reproduction repo: `UKGovernmentBEIS/reward-hacking-misalignment`.

Monitorability / KL thread:
- *Output Supervision Can Obfuscate the CoT* (feedback spillover), 2025
  (arXiv 2511.11584); plus the Qwen replication (arXiv 2601.23086).
- *Exploring RL Effects on CoT* (KL/temp/length sweep), LessWrong, Jan 2026.

Interpretability / probes:
- *Linear Probe Accuracy Scales with Model Size...* (arXiv 2604.13386) — multi-layer
  ensembling, 0.5B–176B.
- *Monitoring Emergent Reward Hacking via Internal Activations* (arXiv 2603.04069)
  — the closest companion to this project.

Infra:
- HF TRL GRPO + vLLM cookbook & vLLM-colocate blog.
- *Keep the Tokens Flowing: Lessons from 16 Open-Source RL Libraries*, HF 2026 —
  for the adapter-only weight-sync throughput story.
- Raschka, *The State of RL for LLM Reasoning* — the lay map.