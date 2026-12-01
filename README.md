# SignalGym

Procedural, automatically verifiable **signal-processing reasoning tasks** for training
and evaluating language models with **reinforcement learning from verifiable rewards (RLVR)**,
plus a full GRPO post-training pipeline (TRL, LoRA, vLLM) for small open models.

* Unlimited fresh problems, one difficulty knob (levels 0 to 4) per task.
* Verifiers checked against independent implementations (scipy, brute-force simulation).
* Reward-hacking audit: trivial strategies and plausible shortcuts score close to 0.
* Strict answer parsing: only the last `<answer>` block counts, hedging scores 0.
* Train / eval separation guaranteed by construction (tested).

**Research question.** On quantitative reasoning, does RL teach a small model to
*compute*, or to *use a tool when it helps*, and how does each regime generalise to
harder, unseen problems?

> Status: work in progress (v0.4). Environment, calibration and first GRPO runs done;
> held-out evaluation of the trained checkpoints is running. See [Status](#status).

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest                    # correctness tests (36)
python scripts/baselines.py         # reward-hacking audit
python scripts/show_examples.py     # one problem per task and level
```

```python
import signalgym as sg

problems = sg.create_dataset("iir_spectral_radius", size=1000, seed=0, levels=[0, 1, 2])
p = problems[0]
print(p.question)
reward = sg.score(model_response, p)   # 1.0 if the last <answer> block is correct
```

## Tasks

| Task | Question |
|---|---|
| `aliasing` | Apparent frequency after sampling, mixing and decimation without anti-aliasing |
| `dominant_frequency` | Frequency and amplitude of the strongest sinusoid in a short noisy signal |
| `iir_spectral_radius` | Largest pole magnitude of a recursive filter (stability margin) |
| `convolution` | IIR impulse responses and FIR convolutions, exact integers |
| `ar_yule_walker` | AR(p) coefficients and noise variance from autocovariances |
| `anomaly_index` | The single anomalous step in a series with trend / seasonality / noise |

See [SPEC.md](SPEC.md) for the design rules, the verification strategy, the
reward-hacking audit, the calibration results and the experimental protocol.

## Zero-shot evaluation (difficulty calibration)

```bash
python scripts/eval_zeroshot.py --backend dummy --n 10                          # pipeline test, no GPU
python scripts/eval_zeroshot.py --model Qwen/Qwen3-1.7B --no-think --max-tokens 2048
```

Results are written chunk by chunk (one file per task and level), so an interrupted
job resumes where it stopped. `summary.md` reports pass@1 with a bootstrap 95% CI,
pass@k, format rate, truncation rate and length. With thinking on, only the text after
`</think>` is scored.

## GRPO training

TRL `GRPOTrainer`, LoRA (r=32, all linear layers), binary verifier reward, 16 prompts x 8
completions per step, no KL term. Resumes from the last checkpoint if interrupted.

```bash
# one GPU per run: vLLM runs inside the trainer process ("colocate" mode)
sbatch --export=ALL,RUN=c-seed0 slurm/grpo_colocate.sbatch --seed 0
# or two GPUs: separate vLLM server on GPU 0, training on GPU 1
sbatch --export=ALL,RUN=s-seed0 slurm/grpo.sbatch --seed 0
# evaluate checkpoints on all 30 cells, then compare with the base model (paired, same problems)
sbatch --export=ALL,RUN=c-seed0 slurm/eval_ckpts.sbatch --n 30
python scripts/compare_eval.py outputs/eval/Qwen3-1.7B-nothink-2048 outputs/eval/c-seed0-checkpoint-400-nothink-2048
```

Training uses the cells where the base model has learning signal
(`signalgym.training.DEFAULT_TRAIN_CELLS`); evaluation covers all 30 cells, so the
other levels measure out-of-distribution generalisation.

## Status

Done:
* 6 task families, 36 tests, reward-hacking audit (two 100 % shortcuts found and removed).
* Zero-shot calibration of Qwen3-0.6B / 1.7B, thinking and non-thinking
  ([SPEC.md, section 6](SPEC.md#6-zero-shot-calibration-v02-50-problems-x-4-samples-per-cell)).
  Thinking mode at a 4096-token budget truncates 90-100 % of completions on most cells;
  Qwen3-1.7B non-thinking is the RL starting point.
* GRPO on Qwen3-1.7B, 2 seeds x 400 steps on one RTX 3090 each (~22 h per run). Mean
  **training** reward per block of 50 steps:

  | steps | 1-50 | 51-100 | 101-150 | 151-200 | 201-250 | 251-300 | 301-350 | 351-400 |
  |---|---|---|---|---|---|---|---|---|
  | seed 0 | 0.51 | 0.67 | 0.73 | 0.76 | 0.76 | 0.76 | 0.78 | 0.78 |
  | seed 1 | 0.50 | 0.65 | 0.71 | 0.74 | 0.76 | 0.79 | 0.80 | 0.83 |

  These numbers are measured on training problems. The held-out comparison with the
  base model (in-distribution and out-of-distribution cells) is in progress.

Next:
* Held-out results for both seeds; learning curve over checkpoints.
* Tool-use condition (Python execution) for the cells the base model cannot solve.
* GRPO vs DPO on preference pairs built from the GRPO rollouts.
* Integration as an [OpenEnv](https://github.com/huggingface/OpenEnv) environment.

## License

MIT
