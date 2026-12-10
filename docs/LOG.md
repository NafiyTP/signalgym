# Experiment log


## 2026-12-10 (night, local PC under WSL, no GPU, no cluster): tool-use condition, code only

Branch `exp/tool-use`. Nothing was run on the cluster. Design: `docs/tool_use.md`.

### Decisions (taken without asking, to be reviewed)
- **TRL integration through `rollout_func`** (experimental in TRL 1.17.1) with `env_mask`, not the
  native `tools=` argument. Checked in the installed source (`trl/trainer/grpo_trainer.py`):
  `tools=` / `environment_factory=` parse JSON `<tool_call>` blocks from the chat template and need
  transformers >= 5; our format is raw `<python>...</python>` code, and the output is appended
  inside the assistant turn on token ids (no re-tokenisation drift). `rollout_func` receives the
  prompt list already repeated G times; any extra returned field reaches the reward functions.
- **Colocate only** for the tool runs: the rollout calls `trainer.vllm_generation.llm` directly.
- **Budget 3072 tokens in total** (model + tool tokens) for the tool condition, vs 2048 model tokens
  for the baseline; model tokens are logged separately (`all/model_tokens`, per cell) for a fair
  comparison. `vllm_max_model_length` 4096 (prompt with system prompt < 800 tokens).
- **batch-size 2 x grad-accum 64** (same 128 completions per step) because sequences are up to
  ~3.9k tokens; to be raised back to 4 x 32 if the smoke test shows enough memory.
- **Stateless calls** (fresh process per block), max 4 executed calls, 5th block answered with a
  limit message. Final bare expression echoed (notebook style).
- **Reward on prose only**: `<python>` and `<output>` blocks are stripped before reading the last
  `<answer>`; tags inside tool output are defanged. No bonus/penalty for calling the tool.
- **Sandbox = pool of zygote processes** (fork per call from a process that already imported
  numpy/scipy): ~10 ms per call instead of 0.5-10 s for a fresh interpreter. Workers =
  `SIGNALGYM_TOOL_WORKERS` (sbatch sets it to the job's CPUs).
- **Default tool training cells** = baseline cells + iir L2-3, dominant L2-3, AR L1-3
  (`DEFAULT_TOOL_TRAIN_CELLS` in `scripts/train_grpo_tool.py`), L4 kept as OOD. Provisional: revise
  after the zero-shot calibration with the tool (cells with pass@1 in [0.05, 0.8]).
- `--tool` evaluation is non-thinking only.

### Checks done locally
- `python -m pytest`: all green (sandbox, multi-turn loop with a scripted model, solvability).
- **Solvability (task 1e)**: `tests/test_tool_solvability.py` reads the numbers from the question
  text only and solves with 3-6 lines of numpy/scipy (`np.roots`, `np.fft.rfft`,
  `scipy.linalg.solve_toeplitz`). On 500 eval problems per cell (seed 10_000): **1.000 on every
  level 0-4** of iir_spectral_radius, dominant_frequency and ar_yule_walker; the snippets also pass
  through the real sandbox. No cell of these three tasks is unsolvable with the tool.
- **CPU smoke test of the whole TRL path** (tiny random Qwen3, scripted policy instead of vLLM,
  real sandbox): `python scripts/train_grpo_tool.py --model trl-internal-testing/tiny-Qwen3ForCausalLM
  --run-name dbg --out <scratch> --debug-cpu --max-steps 2 --train-size 16 --num-generations 4
  --batch-size 4 --grad-accum 2 --max-completion-length 256 --save-steps 2 --tool-workers 2`.
  2 steps OK, checkpoint saved; completion logged as
  `<python>...</python>\n<output>\n0.30000000000000004\n</output>\nSo the radius is <answer>0.3</answer>`;
  TRL counts 47 model tokens out of 74 (tool tokens masked), `all/tool_calls` = 1, truncation 0.
  Not tested: the vLLM path (`make_vllm_generate`), which is the first thing the smoke test checks.

### Length control (roadmap item 2), code only
- Per-cell logs at every step, in TensorBoard (`train/cell/<task>_L<level>/{acc,format_ok,length,truncated}`
  and `train/all/...`), both conditions; tool runs add `tool_calls, called, tool_errors, tool_timeouts,
  tool_calls_refused, model_tokens, fake_output`. Truncated = does not end with `<|im_end|>`/EOS
  (checked: equals TRL's `completions/clipped_ratio` on a CPU run).
- `--overlong-cache N [--overlong-factor f]` in `scripts/train_grpo.py` (and the tool script): DAPO soft
  overlong penalty, 0 up to `max_len - N`, linear to `-f` at `max_len`, added to the verifier reward.
  **Off by default** (N = 0), so existing commands are unchanged. Tested equal to
  `trl.rewards.get_soft_overlong_punishment`. Suggested run: `--overlong-cache 512` at 2048 tokens.
- CPU check: `python scripts/train_grpo.py --model trl-internal-testing/tiny-Qwen3ForCausalLM --run-name dbg2
  --out <scratch> --debug-cpu --max-steps 2 --train-size 16 --num-generations 4 --batch-size 4 --grad-accum 2
  --max-completion-length 64 --overlong-cache 16 --save-steps 2`: OK, `overlong/penalty_mean` = -1 for
  completions that all hit the 64-token budget.

### OpenEnv-style interface (roadmap item 4), code only
- `src/signalgym/env.py`: `SignalGymEnv(cells, seed, tool)` with `reset()`, `step(Action)`, `state`
  (OpenEnv `Environment` API shape, no dependency on the `openenv` package). Single turn: the action is
  the full response, scored, done. With tool: a segment ending in `</python>` is executed and the
  observation is the `<output>` block; any other segment ends the episode and the transcript is scored
  on prose only. Never serves one of the first 200 eval problems of a cell (unless seed = 10_000).
  Example in the README (checked by hand). Not done: the OpenEnv HTTP server / Docker wrapper.

### Extra finding
- `anomaly_index` (also ~0 at L2-4 without a tool) is solvable too: fit level + trend + one sinusoid for
  every period 2..20 by least squares, drop the largest residual, keep the best fit, answer the argmax
  residual (~12 lines). 1.000 on 500 eval problems at every level 0-4. Added to
  `tests/test_tool_solvability.py`, and anomaly L2-3 added to the provisional tool training cells.

## Summary of the night (2026-12-10, 00:10-01:10, local PC, no GPU)

**Done** (branch `exp/tool-use`, local commits only, nothing pushed, `python -m pytest`: 116 passed with Python 3.11; also 115 passed + 1 skipped (no TRL) with Python 3.10)
1. Tool-use condition: design (`docs/tool_use.md`), sandbox (`src/signalgym/tools.py`), multi-turn loop
   (`src/signalgym/multiturn.py`), TRL 1.17 `rollout_func` integration, `scripts/train_grpo_tool.py`,
   `slurm/grpo_tool.sbatch`, `scripts/eval_zeroshot.py --tool`, `slurm/eval_ckpts.sbatch` (GRPO_DIR,
   MAXTOK), `slurm/eval.sbatch` (tool workers), solvability tests (iir, dominant, AR, anomaly: all
   1.000 with a few lines of numpy). Full TRL path checked on CPU with a tiny model and a scripted
   policy (real sandbox, masks, logs, checkpoint).
2. Length control: per-cell length / truncation logs (both conditions) and `--overlong-cache`
   (DAPO soft overlong penalty, off by default), tested against TRL's own implementation.
3. `SignalGymEnv` reset()/step() (single turn and tool), tests, README example.

**Not done / not verifiable here**
- Nothing ran on a GPU: the vLLM path of the rollout (`make_vllm_generate` inside TRL colocate) is only
  tested with fake vLLM objects. The smoke test below is the real check.
- Memory with 3072-token completions on a 3090 is unknown (hence batch 2 x 64).
- Wall-clock per step of the tool runs is unknown (one vLLM call per round, up to ~6 rounds).
- OpenEnv server wrapper; third baseline seed (roadmap 3).

**Problems met**
- On WSL with the repo on /mnt/c, `import scipy` takes ~10 s: a fresh interpreter per tool call was
  unusable, hence the zygote pool (~10 ms per call once warm). On the cluster a cold call would be ~0.5 s;
  the pool is still worth it (up to 128 x 4 calls per step).
- TRL's native `tools=` needs JSON tool calls and transformers >= 5; not suited (see decisions above).
- No cluster access from the PC: `ssh cluster` (gpu-gw.enst.fr, user ywang-24) refused the key in
  `~/.ssh/id_rsa`, `cluster-ext` (via ssh.enst.fr) refused it too, and one password attempt was rejected
  (`Permission denied (publickey,password)`). Nothing was submitted or run on the cluster. To fix from
  the PC: `ssh cluster` by hand (school VPN may be needed), then `ssh-copy-id cluster`.

**What to look at in the smoke test**
- `logs/sg-grpotool-<job>.out`: the `sandbox: [...]` line, no `zygote failed` warning, step time.
- TensorBoard `outputs/grpo_tool/t-smoke/runs`: `train/all/tool_calls`, `train/all/called`,
  `train/all/model_tokens` vs `completions/mean_length` (TRL counts model tokens only), `train/all/truncated`,
  `sampling/importance_sampling_ratio/*` close to 1 (if far from 1, logprobs from the rollout are wrong).
- `outputs/grpo_tool/t-smoke/completions/*.parquet`: completions with `<python>`/`<output>` blocks.
- If OOM: `--batch-size 1 --grad-accum 128`, or `--vllm-gpu-mem 0.30`.

**Commands for tomorrow on the cluster, in order** (max 2 jobs at once; check `squeue -u $USER` first)
```bash
# 0. get the branch (after pushing exp/tool-use from the PC), on the login node
cd ~/signalgym && git fetch origin && git checkout exp/tool-use
source .venv/bin/activate
uv pip install "scipy>=1.10"        # the sandbox imports scipy; no-op if already installed
python -m pytest -q                 # CPU, ~1-2 min
python -c "from signalgym.tools import run_python; print(run_python('np.roots([1, -1.5, 0.56])'))"

# 1. tool smoke test (5 steps) and 2. base-model calibration with the tool, in parallel
sbatch --time=03:00:00 --export=ALL,RUN=t-smoke slurm/grpo_tool.sbatch --max-steps 5 --train-size 200 --save-steps 5
sbatch --export=ALL,MODEL=Qwen/Qwen3-1.7B slurm/eval.sbatch --no-think --tool --max-tokens 3072 --n 30 --samples 4
#    -> outputs/eval/Qwen3-1.7B-nothink-tool-3072/summary.md (pass@1, calls, called, model tokens per cell)
#    revise DEFAULT_TOOL_TRAIN_CELLS in scripts/train_grpo_tool.py (keep cells with pass@1 in [0.05, 0.8]
#    or pass via --cells), and log the decision here

# 3. two seeds x 400 steps (after the smoke test is clean)
sbatch --export=ALL,RUN=t-seed0 slurm/grpo_tool.sbatch --seed 0
sbatch --export=ALL,RUN=t-seed1 slurm/grpo_tool.sbatch --seed 1

# 4. evaluation of every 100-step checkpoint, with the tool, then paired comparison
sbatch --export=ALL,RUN=t-seed0,GRPO_DIR=outputs/grpo_tool,MAXTOK=3072 slurm/eval_ckpts.sbatch --tool --n 30
sbatch --export=ALL,RUN=t-seed1,GRPO_DIR=outputs/grpo_tool,MAXTOK=3072 slurm/eval_ckpts.sbatch --tool --n 30
python scripts/compare_eval.py outputs/eval/Qwen3-1.7B-nothink-tool-3072 \
    outputs/eval/t-seed0-checkpoint-400-nothink-tool-3072 \
    --train-cells "aliasing:0-3,convolution:2-3,iir_spectral_radius:0-3,anomaly_index:1-3,dominant_frequency:0-3,ar_yule_walker:0-3"

# 5. length control (roadmap 2): baseline recipe + soft overlong penalty, 1 seed x 400 steps
sbatch --export=ALL,RUN=c-overlong-seed0 slurm/grpo_colocate.sbatch --seed 0 --overlong-cache 512
sbatch --export=ALL,RUN=c-overlong-seed0 slurm/eval_ckpts.sbatch --n 30
```
