#!/usr/bin/env bash
# Quick status of SignalGym jobs on the cluster: queue, GRPO progress, learning curve, eval progress.
#   bash scripts/status.sh [run ...]        (default runs: every folder in outputs/grpo/)
cd "$(dirname "$0")/.." && source .venv/bin/activate
echo "===== jobs"; squeue -u "$USER" -o "%.10i %.10j %.8T %.10M %.10N"
echo; echo "===== GRPO progress"
for f in $(ls -t logs/sg-grpo*.out 2>/dev/null | head -2); do
  echo "$f: $(tr '\r' '\n' < "$f" | grep -oE '[0-9]+/[0-9]+ \[[^]]*\]' | tail -1)"
  grep -m1 -q OutOfMemoryError "$f" && echo "   !! OutOfMemoryError in this log"
done
echo; echo "===== learning curve (mean reward over blocks of 50 steps)"
python - "$@" << 'PY'
import glob, json, os, sys
runs = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob("outputs/grpo/*"))
for run in runs:
    ck = sorted(glob.glob(f"outputs/grpo/{run}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    if not ck:
        print(f"{run}: no checkpoint yet"); continue
    h = [x for x in json.load(open(ck[-1] + "/trainer_state.json"))["log_history"] if "reward" in x]
    blocks = [h[i:i + 50] for i in range(0, len(h), 50)]
    print(f"{run} (step {h[-1]['step']}): " + "  ".join(f"{sum(float(x['reward']) for x in b) / len(b):.2f}" for b in blocks))
PY
echo; echo "===== evaluations (chunks done / 30)"
for d in outputs/eval/*/; do echo "$(basename "$d"): $(ls "$d"chunk_*.jsonl 2>/dev/null | wc -l)/30"; done
