#!/usr/bin/env bash
# Sync local repo to EC2 (use when code isn't pushed to GitHub yet).
set -euo pipefail

HOST="${1:-grpo-ec2}"
REMOTE_DIR="${2:-/home/ubuntu/qwen-exploration}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Syncing $ROOT to $HOST:$REMOTE_DIR"
rsync -avz --progress \
  --exclude '.venv' \
  --exclude '.git' \
  --exclude 'outputs' \
  --exclude '__pycache__' \
  --exclude '.DS_Store' \
  -e "ssh -i ${HOME}/.ssh/grpo-ec2" \
  "$ROOT/" "$HOST:$REMOTE_DIR/"

echo "==> Running remote setup..."
ssh "$HOST" "cd $REMOTE_DIR && bash scripts/remote_setup.sh"
