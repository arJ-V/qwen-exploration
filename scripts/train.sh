#!/usr/bin/env bash
# Full GRPO training on GPU — run on EC2/RunPod, not local Mac.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${1:-configs/experiments/length_bias.yaml}"

python -m src.train --config "$CONFIG" "$@"
