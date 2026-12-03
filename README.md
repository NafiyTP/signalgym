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

## Key results

GRPO with LoRA on **Qwen3-1.7B** (non-thinking), 2 seeds x 400 steps, one RTX 3090 per run.
All numbers are on **unseen** eval problems, paired with the base model on the same problems
(30 problems x 4 samples per cell, 95% bootstrap CI). Full tables: [results/results.md](results/results.md).

1. **Large gain on the trained levels, reproducible across seeds.** Pass@1 goes from
   **0.35 to 0.78** (seed 0) and **0.84** (seed 1). Most of the gain comes in the first 100 steps.
2. **Compositional generalisation to an unseen harder level.** `aliasing` level 4 chains
   carrier mixing *and* decimation; training only saw each operation alone (levels 2 and 3).
   With a 4096-token budget: base **0.04**, seed 0 **0.84**, seed 1 **0.80**.
3. **A failure that was a length problem, not a reasoning problem.** At 2048 tokens, seed 0
   seemed to lose this skill (0.75 at step 200, 0.28 at step 400). Classifying every failed
   completion showed 70 % were *truncated* and only 2 % were reasoning errors. Seed 0 grew
   verbose on several tasks, including trained ones, while the **aggregate training metrics
   stayed flat** (mean length 900-1100 tokens, 2-7 % truncated): the drift was hidden in the
   average over 12 task cells. Lesson: log length per task and evaluate at several budgets.
4. **Not every transfer is robust.** AR(1) to AR(2) (`ar_yule_walker` level 1): 0.55 for
   seed 1, ~0 for seed 0 even at 4096 tokens. For seed 1 it also falls back from 0.35 (step 400)
   to 0.17 (step 800) at 2048 tokens.
5. **No transfer where hand computation is intractable**: polynomial roots of order 3 to 6,
   16- to 64-point DFTs, AR(3) stay near 0. This motivates the tool-use condition (next step).
6. **Format drift.** 46 % of correct answers (seed 1) end with `\boxed{}` instead of the
   requested `<answer>` tag (accepted as a fallback). RL optimises the reward, not the instruction.
7. **Plateau after 400 steps.** Training seed 1 to 800 steps changes nothing on held-out
   problems: trained levels 0.84 / 0.83 / 0.84 / 0.84 / 0.84 at steps 400 to 800, OOD levels
   between 0.20 and 0.23. More steps of the same recipe do not buy generalisation.

![Held-out accuracy during training](results/fig_learning_curves.png)
![Composition on aliasing level 4](results/fig_aliasing_l4.png)
![Why aliasing level 4 answers fail at 2048 tokens](results/fig_aliasing_l4_outcomes.png)

Regenerate every table and figure from the raw scored completions with
`python scripts/make_report.py` (reads `outputs/`, writes `results/`).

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

## Status and limitations

Done (v0.5): environment (6 task families, 36 tests, reward-hacking audit), zero-shot
calibration of Qwen3-0.6B / 1.7B ([SPEC.md, section 6](SPEC.md#6-zero-shot-calibration-v02-50-problems-x-4-samples-per-cell)),
GRPO on Qwen3-1.7B (2 seeds x 400 steps, seed 1 extended to 800), held-out evaluation and report.

Limitations: 2 seeds; 30 problems per cell; "OOD" means harder levels of the same task
families, not new tasks; general capabilities after RL (e.g. MATH-500) not yet measured;
LoRA only, a single 1.7B model.

Next:
* Length control: per-task length logging and an overlong penalty (DAPO-style reward shaping).
* Tool-use condition (Python execution) for the cells the model cannot solve by hand.
* GRPO vs DPO on preference pairs built from the GRPO rollouts.
* Integration as an [OpenEnv](https://github.com/huggingface/OpenEnv) environment.

## License

MIT
