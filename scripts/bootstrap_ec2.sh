#!/usr/bin/env bash
# One-time bootstrap for a fresh GPU instance (EC2 DL AMI, RunPod, etc.)
# Usage: bash scripts/bootstrap_ec2.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> System packages..."
if command -v apt-get &>/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y git htop tmux
fi

echo "==> Python venv..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "==> Installing project (CUDA PyTorch — adjust index if needed)..."
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"

echo "==> Verifying GPU..."
python - <<'PY'
import torch
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name())
PY

echo "==> Running CPU smoke test..."
bash scripts/smoke_test.sh

echo "==> Bootstrap complete. Set WANDB_API_KEY and HF_TOKEN in ~/.env"
