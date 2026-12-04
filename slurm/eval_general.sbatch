#!/usr/bin/env bash
#SBATCH --job-name=sg-general
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=nodemm01
#SBATCH --output=logs/%x-%j.out
#
# GSM8K + MATH-500 for the base model and GRPO checkpoints (run --download on the login node first).
#   sbatch slurm/eval_general.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/signalgym}"
source .venv/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

python scripts/eval_general.py --tag base
for spec in c-seed0:400 c-seed1:400 c-seed1:800; do
  run=${spec%:*}; step=${spec#*:}
  python scripts/eval_general.py --tag "$run-$step" --adapter "outputs/grpo/$run/checkpoint-$step"
done
python scripts/eval_general.py --compare base c-seed0-400 c-seed1-400 c-seed1-800
