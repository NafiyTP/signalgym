#!/usr/bin/env bash
# One-time setup on the Telecom Paris LTCI cluster (run on the login node gpu-gw).
#   bash cluster/setup.sh
# Installs uv, creates .venv with Python 3.11, installs signalgym + vLLM,
# and pre-downloads the models (compute nodes may not have internet access).
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# the login node kills memory-hungry processes: install with little parallelism
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1

[ -d .venv ] || uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e ".[dev,eval,train]"

# models + tokenizers in the HF cache under $HOME (quota 100 GB)
for m in Qwen/Qwen3-1.7B; do
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$m'))"
done

python -m pytest -q
python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.version.cuda)"
echo
echo "Setup done. Check the GPU driver supports this CUDA version with:"
echo "  srun -p 3090 --gres=gpu:1 --time=00:05:00 nvidia-smi"
