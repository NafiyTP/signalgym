#!/usr/bin/env bash
#SBATCH --job-name=sg-evalckpt
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-12:00:00
#SBATCH --exclude=nodemm01
#SBATCH --output=logs/%x-%j.out
#
# Evaluate every LoRA checkpoint of a GRPO run on ALL cells (in- and out-of-distribution).
#   sbatch --export=ALL,RUN=r1-baseline slurm/eval_ckpts.sbatch
#   sbatch --export=ALL,RUN=r1-baseline,EVERY=100 slurm/eval_ckpts.sbatch --n 30
#   tool runs (Python tool at eval too, 3072-token total budget):
#   sbatch --export=ALL,RUN=t-seed0,GRPO_DIR=outputs/grpo_tool,MAXTOK=3072 slurm/eval_ckpts.sbatch --tool --n 30
# Already evaluated chunks are skipped, so resubmitting resumes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/signalgym}"
source .venv/bin/activate

RUN="${RUN:?set RUN=<run name>}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
EVERY="${EVERY:-100}"   # evaluate checkpoints whose step is a multiple of EVERY (plus final)
GRPO_DIR="${GRPO_DIR:-outputs/grpo}"
MAXTOK="${MAXTOK:-2048}"
export SIGNALGYM_TOOL_WORKERS="${SLURM_CPUS_PER_TASK:-4}"
export VLLM_USE_FLASHINFER_SAMPLER=0  # no nvcc on the cluster: avoid FlashInfer JIT sampler
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

for ckpt in $(ls -d "$GRPO_DIR"/"$RUN"/checkpoint-* "$GRPO_DIR"/"$RUN"/final 2>/dev/null | sort -V); do
  step="${ckpt##*-}"
  if [[ "$ckpt" != */final && $((step % EVERY)) -ne 0 ]]; then continue; fi
  echo "=== $ckpt"
  python scripts/eval_zeroshot.py --model "$MODEL" --adapter "$ckpt" --no-think --max-tokens "$MAXTOK" "$@"
done
