#!/usr/bin/env bash
#SBATCH --job-name=sg-grpo1
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-12:00:00
#SBATCH --output=logs/%x-%j.out
#
# GRPO on ONE RTX 3090: vLLM runs inside the trainer process ("colocate" mode),
# sharing the GPU (about 35 % for vLLM, the rest for LoRA training).
# No HTTP server, no cross-GPU weight transfer. Two runs fit at once on 2 GPUs.
#   sbatch --export=ALL,RUN=c-smoke slurm/grpo_colocate.sbatch --max-steps 5 --train-size 200 --save-steps 5
#   sbatch --export=ALL,RUN=c-seed0 slurm/grpo_colocate.sbatch --seed 0
# Resubmitting with the same RUN resumes from the last checkpoint.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/signalgym}"
source .venv/bin/activate

RUN="${RUN:?set RUN=<run name>}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
export VLLM_USE_FLASHINFER_SAMPLER=0  # no nvcc on the cluster: avoid FlashInfer JIT sampler
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# single-process "distributed" setup expected by TRL's colocate mode
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

echo "job $SLURM_JOB_ID on $(hostname) | run $RUN | model $MODEL | colocate"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python scripts/train_grpo.py --model "$MODEL" --run-name "$RUN" --vllm-mode colocate "$@"
