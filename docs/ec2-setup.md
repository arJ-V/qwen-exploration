# EC2 setup checklist

Instance: **3.81.97.133** (us-east-1) · SSH alias: `grpo-ec2`

## 1. Unblock SSH (required — connection currently times out)

In **AWS Console → EC2 → Instances → your instance → Security**:

1. Click the security group → **Edit inbound rules**
2. Add rule:
   - Type: **SSH**
   - Port: **22**
   - Source: **My IP** (or your current IP — not `0.0.0.0/0` unless temporary)
3. Save

Also confirm:
- Instance state = **Running**
- Key pair at launch = the one matching `~/.ssh/grpo-ec2`
- Public IP still **3.81.97.133** (changes if you stop/start without Elastic IP)

## 2. Test SSH from your Mac

```bash
ssh grpo-ec2 'nvidia-smi'
```

If `ubuntu` fails, try `ec2-user` (Amazon Linux AMI):

```bash
ssh -i ~/.ssh/grpo-ec2 ec2-user@3.81.97.133 nvidia-smi
```

## 3. Bootstrap the project on the instance

**Option A — pipe script (before repo is cloned):**

```bash
scp -i ~/.ssh/grpo-ec2 scripts/remote_setup.sh grpo-ec2:~/
ssh grpo-ec2 'REPO_URL=<your-git-url> bash ~/remote_setup.sh'
```

**Option B — after clone:**

```bash
ssh grpo-ec2
git clone https://github.com/<you>/qwen-exploration.git
cd qwen-exploration && bash scripts/remote_setup.sh
```

## 4. Cursor Remote-SSH (so the agent can run commands on GPU)

1. Cursor → **Remote-SSH: Connect to Host** → `grpo-ec2`
2. Open folder: `/home/ubuntu/qwen-exploration`
3. Tell the agent: "connected, continue setup"

## 5. Secrets (when ready to train)

On EC2, create `~/.env`:

```bash
export WANDB_API_KEY="..."
export HF_TOKEN="..."   # optional for Qwen2.5-0.5B
```

Add to `~/.bashrc`: `[ -f ~/.env ] && set -a && source ~/.env && set +a`

## 6. First GPU run

```bash
source ~/qwen-exploration/.venv/bin/activate
cd ~/qwen-exploration
bash scripts/train.sh configs/experiments/length_bias.yaml
```

(`train.py` still needs the dataset loop wired — agent will finish after SSH works.)
