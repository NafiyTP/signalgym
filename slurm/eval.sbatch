#!/usr/bin/env bash
#SBATCH --job-name=sg-eval
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --exclude=nodemm01
#SBATCH --output=logs/%x-%j.out
#
# Zero-shot difficulty calibration on one RTX 3090.
#   sbatch slurm/eval.sbatch                                   # Qwen3-0.6B, thinking on
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-1.7B slurm/eval.sbatch
#   with the Python tool (non-thinking, 3072-token total budget):
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-1.7B slurm/eval.sbatch --no-think --tool --max-tokens 3072 --n 30
#   sbatch slurm/eval.sbatch --n 20 --levels 0 2 4              # extra args go to the script
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/signalgym}"
source .venv/bin/activate

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
export VLLM_USE_FLASHINFER_SAMPLER=0  # no nvcc on the cluster: avoid FlashInfer JIT sampler
export HF_HUB_OFFLINE=1          # models were pre-downloaded by cluster/setup.sh
export TOKENIZERS_PARALLELISM=false
export SIGNALGYM_TOOL_WORKERS="${SLURM_CPUS_PER_TASK:-4}"  # sandbox processes (--tool only)

echo "job $SLURM_JOB_ID on $(hostname) | model $MODEL"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python scripts/eval_zeroshot.py --model "$MODEL" "$@"
