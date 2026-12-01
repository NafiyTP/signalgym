# SignalGym specification (v0.1)

## 1. Goal

A library of **procedurally generated, automatically verifiable** signal-processing
reasoning tasks for **RL with verifiable rewards (RLVR)**, with a single difficulty knob
per task (`level` 0 to 4) and unlimited fresh instances.

Existing work in this domain is evaluation only: EMRB (raw RF signals, 200 problems,
tool-based), SensorBench, CME-SpectrumBench. None of them is a training environment with
controllable difficulty. Reasoning Gym (100+ tasks) has no signal / time-series task.

## 2. Research question

> On quantitative reasoning tasks, does RL teach a small model to **compute**, or to
> **use a tool when it is useful**, and how does each regime generalise?

Because SignalGym controls exactly how much arithmetic a problem needs (from "know the
folding rule" to "find the roots of a degree-6 polynomial"), it can separate the two.

## 3. Interface

```python
import signalgym as sg
problems = sg.create_dataset("aliasing", size=1000, seed=0, levels=[0, 1, 2])
p = problems[0]              # p.question, p.answer, p.metadata (Reasoning-Gym compatible)
reward = sg.score(model_response, p)   # in [0, 1]
```

* The model must answer inside `<answer>...</answer>`. Only the **last** block is read
  (fallback: last `\boxed{}`).
* A scalar answer must contain exactly one number, a list answer exactly the expected
  number of values. Hedging (listing several candidates) scores 0.
* Rewards are binary (all values within tolerance).
* Reproducible: one independent RNG per (task, seed, index, level).

## 4. Tasks

| Task | What is asked | Level 0 -> 4 | Tolerance |
|---|---|---|---|
| `aliasing` | Apparent frequency of a tone after sampling (L0-1), decimation (L2), mixing with a carrier (L3), mixing + decimation (L4) | larger ratios f0/fs, more stages, 2 tones | exact integer (Hz) |
| `dominant_frequency` | Frequency **and amplitude** of the strongest sinusoid in N noisy samples | N = 8 -> 64, 1 -> 3 sinusoids, noise, DC offset | f: half a DFT bin, A: 10 % |
| `iir_spectral_radius` | Largest pole magnitude of y[n] = sum a_k y[n-k] + x[n] | order 2 (complex pair) -> 2 -> 3 -> 4 -> 6 | 0.005 |
| `convolution` | IIR impulse response, K=6 (L0) / K=8 (L2); full FIR convolution 3x3 (L1), 4x5 (L3), 6x6 (L4) | ordered by measured zero-shot accuracy (v0.2 calibration) | exact integers |
| `ar_yule_walker` | AR(p) coefficients (and noise variance) from autocovariances / autocorrelations | p = 1 -> 3, with or without sigma^2 | 0.01 (sigma^2: 2 %) |
| `anomaly_index` | Index of the single anomalous step in a series | constant -> trend -> seasonal -> trend + seasonal -> contextual anomaly | exact index |

Design rules (from the Reasoning Gym contribution guide):
* no yes / no or multiple-choice answers (e.g. "is the filter stable?" becomes "give the
  spectral radius");
* instances are rejected and redrawn when the answer is ambiguous (two near-equal
  spectral peaks, an anomaly not clearly the largest residual, a radius on a rounding
  boundary, ...);
* `anomaly_index` levels 2 to 4 only keep instances where "the most extreme value" is
  **not** the anomaly.

## 5. Verification

`tests/test_tasks.py` checks every task against an **independent** implementation:
brute-force simulation + FFT (aliasing), `numpy.fft` (dominant frequency),
`scipy.signal.tf2zpk` (poles), `scipy.signal.lfilter` / `convolve` (convolution),
`scipy.linalg.solve_toeplitz` (Yule-Walker). Plus determinism, format and anti-hedging tests.

### Reward-hacking audit (`scripts/baselines.py`, 500 test problems per cell)

* **Mode** (always give the most frequent training answer): <= 0.016 everywhere except
  `anomaly_index`, where it equals the 1/N chance level (0.05 at L0, 0.03 at L2).
* **Heuristic shortcuts**: <= 0.015 everywhere except
  * `anomaly_index` L0 (1.00) and L1 (0.62): warm-up levels, by design the heuristic is the right answer;
  * `aliasing` (0.25-0.50): "forget to fold" is correct half of the time by symmetry; no
    single shortcut can exceed ~50 %;
  * `dominant_frequency` L0 (0.19), L1 (0.08), L2 (0.02).

### Train / eval separation

Evaluation uses seed 10_000. `signalgym.training.build_rows` drops any training problem
whose question appears in the first 200 eval problems of its cell, and any duplicate
within a cell (tested). Some cells have a finite problem space (e.g. `convolution` L0,
a few thousand distinct filters); duplicates are then removed rather than repeated
silently. Found and fixed in v0.3: before, 25 of 20,000 training prompts were also eval
prompts (22 of them in the `convolution` IIR K=8 cell, i.e. 1.3 % of that cell).

## 6. Zero-shot calibration (v0.2, 50 problems x 4 samples per cell)

* **Thinking mode is unusable at a 4096-token budget**: 90-100 % truncated completions on
  most cells (overthinking). For Qwen3-1.7B, non-thinking mode at 2048 tokens is better on
  18/30 cells, worse on 6 (5 of them `convolution`: long exact arithmetic), tied on 6 (both 0).
* **Qwen3-0.6B is too weak** (non-thinking): near 0 except `iir_spectral_radius` L0-1 (~0.4).
* **Qwen3-1.7B non-thinking is the RL starting point.** Cells with learning signal
  (pass@1 roughly 0.05-0.8): aliasing L0-3, convolution IIR K=8 and FIR 4x5, iir L0-1,
  anomaly L1, dominant L0-1, ar_yule_walker L0 (`signalgym.training.DEFAULT_TRAIN_CELLS`).
* **Cells at 0 even with pass@4**: iir L2-4, dominant L2-4, ar_yule_walker L1-4, anomaly L2-4.
  These are the targets of the tool-use condition.

## 7. Experimental protocol

* Model: Qwen3-1.7B, non-thinking, 2048-token completions. Hardware: 2x RTX 3090
  (GPU 0: `trl vllm-serve`, GPU 1: training).
* GRPO (TRL 1.17, DAPO loss, no KL), LoRA r=32 on all linear layers, lr 2e-5, G=8,
  16 prompts x 8 completions per step, binary verifier reward.
* Conditions: zero-shot / SFT on algorithmic traces / GRPO / SFT then GRPO,
  each **with and without** a Python tool.
* Metrics: accuracy per task and level, out-of-distribution levels (train L0-2, test L3-4),
  held-out task families, no regression on MATH-500, response length, tool-call rate
  and usefulness, transfer to **EMRB** (external benchmark we did not build).
* Statistics: >= 3 seeds, bootstrap confidence intervals, paired comparisons.
* Reward-hacking monitoring during training: answer-distribution entropy, format
  violations, reward on the shortcut strategies above.

## 8. Roadmap

1. v0.1 (this): 6 tasks, tests, audit.
2. Algorithmic reasoning traces generated by the solvers (for the SFT condition).
3. Integrations: OpenEnv environment, `verifiers` environment (Prime Intellect Hub),
   Reasoning Gym adapter.
4. Zero-shot evaluation of open models across levels (difficulty calibration).
5. GRPO runs and the tool vs no-tool study.
