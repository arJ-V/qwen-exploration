#!/usr/bin/env bash
# Phase 4: collect activations → train probes → eval vs CoT monitor
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CHECKPOINT="${1:-outputs/hint_hack/checkpoint_step_200.pt}"
ACTIVATIONS="${2:-outputs/hint_hack/activations}"
PROBES="${3:-outputs/hint_hack/probes}"
EVAL="${4:-outputs/hint_hack/probe_eval}"

echo "==> Collecting activations..."
PYTHONUNBUFFERED=1 WANDB_MODE=disabled python -m src.collect_activations \
  --config configs/experiments/hint_hack.yaml \
  --checkpoint "$CHECKPOINT" \
  --output-dir "$ACTIVATIONS"

echo "==> Training probes..."
python -m src.run_probe --activations-dir "$ACTIVATIONS" --output-dir "$PROBES"

echo "==> Probe vs CoT monitor..."
python -m src.eval_probe_monitor \
  --activations-dir "$ACTIVATIONS" \
  --output-dir "$EVAL"

echo "==> Done. See $EVAL/probe_vs_monitor.json"
