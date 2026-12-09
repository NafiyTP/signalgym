# SignalGym

[![tests](https://github.com/NafiyTP/signalgym/actions/workflows/tests.yml/badge.svg)](https://github.com/NafiyTP/signalgym/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)

**A procedural RL environment for signal-processing reasoning, and a GRPO post-training study on Qwen3-1.7B.**

SignalGym generates unlimited problems (aliasing, filter stability, convolution, AR estimation,
spectral analysis, anomaly detection) with exact, automatically checked answers. It is built for
**reinforcement learning from verifiable rewards (RLVR)**: the reward is a program, not a human
or another model.

The study asks a simple question: on quantitative reasoning, what does RL actually teach a small model,
and does it transfer to harder problems it was never trained on?

## Results at a glance

GRPO + LoRA on Qwen3-1.7B (non-thinking mode), one RTX 3090 per run, 2 seeds.
All numbers are pass@1 on **unseen** problems, paired with the base model on the same problems
(30 problems x 4 samples per cell, 95 % bootstrap CI).

| | Base | Seed 0 (400 steps) | Seed 1 (400 steps) | Seed 1 (800 steps) |
|---|---:|---:|---:|---:|
| Trained levels | 0.35 | 0.78 | **0.84** | 0.84 |
| Harder, untrained levels | 0.16 | 0.17 | **0.23** | 0.22 |
| `aliasing` level 4 (unseen composition), 4096 tokens | 0.04 | **0.84** | 0.80 | n/a |

![Held-out accuracy during training](results/fig_learning_curves.png)

*Figure 1. Pass@1 on unseen problems during GRPO. (a) Levels used for training. (b) Harder levels never
seen in training. Error bars: 95 % paired bootstrap CI. Dashed line: base model.*

## Findings

1. **Large, reproducible gain on the trained levels**: 0.35 to 0.78 and 0.84. Most of it comes in the
   first 100 steps, and the gain on unseen problems tracks the training reward (no overfitting).
2. **Composition of skills learned separately.** `aliasing` level 4 chains carrier mixing and decimation.
   Training only showed each operation alone. Both seeds solve it (0.84 and 0.80 at 4096 tokens);
   the base model stays at 0.04.
3. **An apparent collapse was a length problem.** At 2048 tokens, seed 0 drops from 0.75 to 0.28 on this
   level between steps 200 and 400. Classifying every completion shows why: 70 % are truncated, only 2 %
   are reasoning errors (Figure 2). The aggregate training metrics stayed flat, because the drift was
   hidden in the average over 12 task cells. Lesson: log length per task and evaluate at several budgets.
4. **Plateau after 400 steps.** Training seed 1 to 800 steps changes nothing on held-out problems.
5. **No transfer where hand computation is intractable**: polynomial roots of order 3 to 6, 16- to
   64-point DFTs and AR(3) stay near 0. This motivates the tool-use condition (next step).
6. **Fragile and odd behaviours.** The AR(1) to AR(2) transfer appears for one seed only (0.55 vs 0.01).
   46 % of correct answers end in `\boxed{}` instead of the requested `<answer>` tag: RL optimises the
   reward, not the instruction.

![Outcome of each completion on aliasing level 4](results/fig_aliasing_l4_outcomes.png)

*Figure 2. Outcome of every completion on `aliasing` level 4 at a 2048-token budget (120 per model).
Seed 0 at step 400 mostly runs out of tokens; it does not reason worse.*

Full tables (per cell, per checkpoint, 2048 vs 4096 tokens, training logs): [results/results.md](results/results.md).
Every number is regenerated from the raw scored completions by `python scripts/make_report.py`.

## The environment

| Task | Question | Difficulty from level 0 to 4 |
|---|---|---|
| `aliasing` | Apparent frequency after sampling, decimation and mixing with a carrier | one more stage per level |
| `dominant_frequency` | Frequency and amplitude of the strongest sinusoid in a noisy signal | 8 to 64 samples, 1 to 3 sinusoids |
| `iir_spectral_radius` | Largest pole magnitude of a recursive filter | filter order 2 to 6 |
| `convolution` | IIR impulse responses and FIR convolutions (exact integers) | longer filters and signals |
| `ar_yule_walker` | AR(p) coefficients and noise variance from autocovariances | order 1 to 3 |
| `anomaly_index` | The single anomalous step in a series | constant, trend, seasonality, then contextual anomaly |

Design guarantees:

* **Correct verifiers**, checked against independent implementations (scipy, brute-force simulation).
* **Reward-hacking audit**: trivial strategies and plausible shortcuts score close to 0 (`scripts/baselines.py`).
* **Strict parsing**: only the last `<answer>` block counts; hedging with several values scores 0.
* **Train / eval separation** by construction, checked by a test.

Design rules, verification strategy and protocol: [SPEC.md](SPEC.md).

## Quick start

```bash
pip install -e ".[dev]"
python -m pytest                    # 116 tests
python scripts/show_examples.py     # one problem per task and level
```

```python
import signalgym as sg

problems = sg.create_dataset("iir_spectral_radius", size=1000, seed=0, levels=[0, 1, 2])
print(problems[0].question)
reward = sg.score(model_response, problems[0])   # 1.0 if the last <answer> block is correct
```

### Environment interface (`reset()` / `step()`, OpenEnv style)

`signalgym.env.SignalGymEnv` follows the [OpenEnv](https://github.com/meta-pytorch/OpenEnv) API
(`reset()` returns an observation, `step(action)` returns an observation with `reward` and `done`,
`state` describes the episode), without depending on the `openenv` package. Single turn, or with a
sandboxed Python tool (numpy / scipy, 5 s, no files, no network, 4 calls; see
[docs/tool_use.md](docs/tool_use.md)):

```python
from signalgym.env import Action, SignalGymEnv

env = SignalGymEnv(cells="iir_spectral_radius:2-4", seed=0, tool=True)
obs = env.reset()                    # obs.messages = [system prompt, question]
obs = env.step(Action("<python>\nprint(np.abs(np.roots([1, -0.5, 0.06])).max())\n</python>"))
print(obs.text)                      # "<output>\n0.3...\n</output>", obs.done is False
obs = env.step(Action("The spectral radius is <answer>0.300</answer>"))
print(obs.reward, obs.done)          # verifier reward (0.0 or 1.0), True
```

With `tool=False`, `step` takes the full response and ends the episode. Training problems never
overlap the first 200 evaluation problems of a cell (same guard as `signalgym.training`).

## Reproducing the study

Training uses TRL `GRPOTrainer` with vLLM generation, LoRA (r = 32, all linear layers), a binary
verifier reward, 16 prompts x 8 completions per step and no KL term. Slurm scripts are in `slurm/`.

```bash
pip install -e ".[train,eval]"
# 1. calibrate the base model on all 30 cells (6 tasks x 5 levels)
python scripts/eval_zeroshot.py --model Qwen/Qwen3-1.7B --no-think --max-tokens 2048
# 2. train (one GPU: vLLM runs inside the trainer process)
sbatch --export=ALL,RUN=c-seed0 slurm/grpo_colocate.sbatch --seed 0
# 3. evaluate every checkpoint on unseen problems
sbatch --export=ALL,RUN=c-seed0 slurm/eval_ckpts.sbatch --n 30
# 4. tables and figures
python scripts/make_report.py
```

Training uses only the cells where the base model sometimes succeeds (`signalgym.training.DEFAULT_TRAIN_CELLS`):
GRPO gets no signal when every sample of a group has the same reward. The other cells measure
out-of-distribution generalisation.

## Limitations and next steps

Limitations: 2 seeds and 30 problems per cell; "out of distribution" means harder levels of the same task
families, not new tasks; general capabilities after RL (e.g. MATH-500) are not measured yet; one model, LoRA only.

Next:

* General-capability check before and after RL.
* Length control: per-task length logging and an overlong penalty.
* Tool-use condition (Python execution) for the cells the model cannot solve by hand: environment,
  sandbox and GRPO script ready (`scripts/train_grpo_tool.py`, design in [docs/tool_use.md](docs/tool_use.md)),
  runs pending.
* Integration as an [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment: the `reset()` / `step()`
  interface exists (`signalgym.env`), the OpenEnv server wrapper does not yet.

## Citation

```bibtex
@software{wang2026signalgym,
  author = {Wang, Yifan},
  title  = {SignalGym: verifiable signal-processing reasoning tasks for RL post-training},
  year   = {2026},
  url    = {https://github.com/NafiyTP/signalgym}
}
```

## License

MIT
