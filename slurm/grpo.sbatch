#!/usr/bin/env bash
#SBATCH --job-name=sg-grpo
#SBATCH --partition=3090
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-12:00:00
#SBATCH --output=logs/%x-%j.out
#
# GRPO on 2x RTX 3090: GPU 0 = vLLM generation server, GPU 1 = LoRA training.
#   sbatch --export=ALL,RUN=r1-baseline slurm/grpo.sbatch
#   sbatch --export=ALL,RUN=lr5e-5 slurm/grpo.sbatch --lr 5e-5      # extra args -> train_grpo.py
# Resubmitting with the same RUN resumes from the last checkpoint.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/signalgym}"
source .venv/bin/activate

RUN="${RUN:?set RUN=<run name>}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
PORT=$((8000 + SLURM_JOB_ID % 1000))   # avoid clashes if two jobs share a node
export VLLM_USE_FLASHINFER_SAMPLER=0  # no nvcc on the cluster: avoid FlashInfer JIT sampler
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

echo "job $SLURM_JOB_ID on $(hostname) | run $RUN | model $MODEL | port $PORT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

CUDA_VISIBLE_DEVICES=0 trl vllm-serve --model "$MODEL" --port "$PORT" \
  --gpu_memory_utilization 0.75 --max_model_len 4096 --enable_prefix_caching true \
  > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "vLLM server ready after $((i * 5)) s"; break; fi
  if ! kill -0 $SERVER 2>/dev/null; then echo "vLLM server died, see logs/vllm-$SLURM_JOB_ID.log"; exit 1; fi
  sleep 5
done

CUDA_VISIBLE_DEVICES=1 python scripts/train_grpo.py --model "$MODEL" --run-name "$RUN" --vllm-port "$PORT" "$@"
