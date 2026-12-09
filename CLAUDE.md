# SignalGym: instructions for Claude Code on the LTCI cluster

You work autonomously on this repository, on the login node of the Télécom Paris LTCI GPU
cluster (gpu-gw). The owner (Yifan) checks in occasionally. Work in French when you write
to him, in English in code, docs and commits. No em-dashes in prose.

## Project in one paragraph
SignalGym is a procedural RLVR environment for signal-processing reasoning (6 task families x
5 levels, exact verifiers, reward-hacking audit, train/eval split by seed: train seed 0, eval
seed 10_000). We post-trained Qwen3-1.7B (non-thinking, 2048 tokens) with TRL GRPO + LoRA
(r=32, all-linear, beta=0, DAPO loss, 16 prompts x 8 completions/step). Results (see README.md,
results/results.md): trained levels 0.35 -> 0.84 (2 seeds), OOD levels 0.16 -> 0.23,
aliasing L4 composition 0.04 -> 0.84 at 4096 tokens, seed-0 "collapse" = 70% truncation,
plateau after 400 steps, GSM8K 0.832 -> 0.853, MATH-500 0.720 -> 0.752 (n.s.). Cells that need
heavy computation (IIR order >= 3 roots, 16-64 point DFTs, AR(>=2)) stay near 0.

## Cluster rules (hard constraints)
- NEVER run GPU work or anything heavy on the login node. Login node: editing, git, tests on
  CPU (`python -m pytest`), short scripts, `sbatch`, `squeue`, reading logs.
- All GPU work goes through `sbatch` (see slurm/). Partition `3090` (RTX 3090 24 GB),
  qos-student: max 36 h per job, 4 CPUs per GPU. Always `--exclude=nodemm01` (foreign process).
- At most 2 jobs of yours queued or running at the same time. Check `squeue -u $USER` first.
- Env vars in every GPU job: `VLLM_USE_FLASHINFER_SAMPLER=0` (no nvcc), `HF_HUB_OFFLINE=1`
  (compute nodes may lack internet: download models/datasets on the login node first),
  `TOKENIZERS_PARALLELISM=false`. Single-GPU training = `slurm/grpo_colocate.sbatch`
  (vLLM colocate, --vllm-gpu-mem 0.30-0.35).
- Python env: `source .venv/bin/activate` (uv, Python 3.11). Install with `uv pip install ...`;
  if a build is heavy, run it with `srun --partition=3090 --cpus-per-task=4 --time=00:30:00`.
- Disk quota 100 GB in $HOME (`myquota`). Do not keep optimizer states you do not need;
  never delete anything under outputs/ that an existing result depends on.
- Commits are Yifan's: never add a Co-Authored-By trailer, a "Generated with Claude Code"
  line or any other mention of Claude in commit messages, PR texts or code comments.
- Never push to GitHub, never publish to Hugging Face, never delete checkpoints without
  Yifan's explicit OK. Commit locally on a branch (`git checkout -b exp/<name>`), he pushes.

## How to work
- Before any long run: a smoke test (`--max-steps 5` or `--n 2`) in a short job.
- Every experiment gets an entry in `docs/LOG.md`: date, goal, exact command, job id,
  result (numbers + where the raw files are), conclusion. Write negative results too.
- Evaluate on unseen problems only (eval seed 10_000), paired with the base model
  (`scripts/compare_eval.py`), report 95% bootstrap CIs. Do not claim a result whose CI
  includes 0 as a gain.
- Keep the tests green (`python -m pytest`) and add tests for every new verifier or parser.
- When a job fails, read the log, fix, resubmit once; if it fails twice the same way, stop
  and write the problem in docs/LOG.md for Yifan.

## Roadmap (do in this order)
1. Tool-use condition (main research piece). Multi-turn: the model may write
   `<python>...</python>`; the environment runs it in a sandbox (subprocess, numpy/scipy only,
   timeout 5 s, no network, no file writes, output truncated to ~1 kB), returns
   `<output>...</output>`, the model continues until `<answer>`. Same verifier reward.
   Questions: do the intractable cells become solvable? does the model learn to call the tool
   only when useful (log tool calls per cell)? OOD generalisation with vs without tool?
   Check what TRL 1.17 GRPOTrainer supports for tools / multi-turn rollouts before writing
   a custom loop. Write the design in docs/tool_use.md first, then code + tests, then a
   smoke test, then 2 seeds x 400 steps, then evaluation on all 30 cells.
2. Length control: per-task length logging during training + overlong penalty (DAPO-style
   soft penalty); 1 seed x 400 steps; does it prevent the seed-0 truncation drift?
3. Third seed of the baseline (no tool) to firm up the main numbers.
4. OpenEnv-style interface (reset()/step()) around the environment, with tests.
