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
