#!/usr/bin/env bash
# Pull EC2 working tree back to local repo (run on your Mac, then git commit/push).
#
# Usage:
#   bash scripts/sync_from_ec2.sh                  # code only
#   bash scripts/sync_from_ec2.sh --figures        # code + outputs/figures/
#   bash scripts/sync_from_ec2.sh grpo-ec2 /path   # custom host/dir
set -euo pipefail

SYNC_FIGURES=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --figures)
      SYNC_FIGURES=true
      shift
      ;;
    -h | --help)
      echo "Usage: $0 [--figures] [host] [remote_dir]"
      echo ""
      echo "  --figures   Also pull outputs/figures/ (for README plots)"
      echo "  host        SSH host alias (default: grpo-ec2)"
      echo "  remote_dir  Path on EC2 (default: /home/ubuntu/qwen-exploration)"
      exit 0
      ;;
    *)
      break
      ;;
  esac
done

HOST="${1:-grpo-ec2}"
REMOTE_DIR="${2:-/home/ubuntu/qwen-exploration}"
SSH_KEY="${SSH_KEY:-${HOME}/.ssh/grpo-ec2}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

RSYNC_EXCLUDES=(
  --exclude '.venv'
  --exclude '.git'
  --exclude 'outputs'
  --exclude '__pycache__'
  --exclude '.pytest_cache'
  --exclude '.DS_Store'
)

echo "==> Syncing $HOST:$REMOTE_DIR → $ROOT"
rsync -avz --progress \
  "${RSYNC_EXCLUDES[@]}" \
  -e "ssh -i ${SSH_KEY}" \
  "$HOST:$REMOTE_DIR/" "$ROOT/"

if [[ "$SYNC_FIGURES" == true ]]; then
  echo "==> Pulling figures..."
  mkdir -p "$ROOT/outputs/figures"
  rsync -avz --progress \
    -e "ssh -i ${SSH_KEY}" \
    "$HOST:$REMOTE_DIR/outputs/figures/" "$ROOT/outputs/figures/"
fi

echo ""
echo "==> Done. Next steps:"
echo "    git status"
echo "    git diff"
echo "    git add -p && git commit && git push"
