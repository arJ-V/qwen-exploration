#!/usr/bin/env bash
# Run ON the EC2 instance after SSH works (or via: ssh grpo-ec2 'bash -s' < scripts/remote_setup.sh)
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/arJ-V/qwen-exploration.git}"
REPO_DIR="${REPO_DIR:-$HOME/qwen-exploration}"

echo "==> Installing system packages..."
if command -v apt-get &>/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y git htop tmux python3-venv python3-pip
fi

echo "==> GPU check..."
nvidia-smi || { echo "ERROR: nvidia-smi failed"; exit 1; }

echo "==> Repo directory..."
if [[ -d "$REPO_DIR" ]]; then
  cd "$REPO_DIR"
  echo "Using existing $REPO_DIR (rsync or prior clone)"
elif [[ -n "${REPO_URL:-}" ]]; then
  git clone "$REPO_URL" "$REPO_DIR"
  cd "$REPO_DIR"
else
  echo "ERROR: $REPO_DIR missing and REPO_URL unset"
  exit 1
fi

echo "==> Python venv + CUDA deps..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev]"

echo "==> Verify CUDA PyTorch..."
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA not available"
print("GPU:", torch.cuda.get_device_name())
PY

echo "==> Smoke test..."
bash scripts/smoke_test.sh

echo ""
echo "==> Remote setup complete."
echo "Next: add secrets to ~/.env (WANDB_API_KEY, HF_TOKEN optional)"
echo "Then: bash scripts/train.sh configs/experiments/length_bias.yaml"
