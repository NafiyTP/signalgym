#!/usr/bin/env bash
#SBATCH --job-name=sg-grpotool
#SBATCH --partition=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-12:00:00
#SBATCH --exclude=nodemm01
#SBATCH --output=logs/%x-%j.out
#
# GRPO with a Python tool on ONE RTX 3090 (vLLM colocate, multi-turn rollout through
# TRL's rollout_func; design in docs/tool_use.md). The sandbox uses the job's CPUs.
#   sbatch --export=ALL,RUN=t-smoke slurm/grpo_tool.sbatch --max-steps 5 --train-size 200 --save-steps 5
#   sbatch --export=ALL,RUN=t-seed0 slurm/grpo_tool.sbatch --seed 0
# Resubmitting with the same RUN resumes from the last checkpoint.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/signalgym}"
source .venv/bin/activate

RUN="${RUN:?set RUN=<run name>}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
export VLLM_USE_FLASHINFER_SAMPLER=0  # no nvcc on the cluster: avoid FlashInfer JIT sampler
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRL_EXPERIMENTAL_SILENCE=1
export SIGNALGYM_TOOL_WORKERS="${SLURM_CPUS_PER_TASK:-4}"
# single-process "distributed" setup expected by TRL's colocate mode
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

echo "job $SLURM_JOB_ID on $(hostname) | run $RUN | model $MODEL | tool | colocate"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# sandbox sanity check before loading the model (fails fast if the node cannot fork / import scipy)
python -c "from signalgym.tools import run_python; r = run_python('print(np.roots([1, -1.5, 0.56]))'); print('sandbox:', r.output); assert not r.error"
python scripts/train_grpo_tool.py --model "$MODEL" --run-name "$RUN" --vllm-mode colocate --vllm-gpu-mem 0.35 "$@"
