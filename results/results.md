# SignalGym results

Base model: `Qwen3-1.7B` (non-thinking, 2048-token budget). Paired comparisons on the same eval problems (seed 10000, first 30 per cell, 4 samples each); 95% bootstrap CI over problems.

![fig_learning_curves.png](fig_learning_curves.png)
![fig_aliasing_l4.png](fig_aliasing_l4.png)
![fig_aliasing_l4_outcomes.png](fig_aliasing_l4_outcomes.png)
![fig_training.png](fig_training.png)

## Held-out accuracy over training

| run | step | trained levels | OOD levels |
|---|---:|---|---|
| c-seed0 | 100 | 0.347 -> **0.759** (+0.412 [+0.373, +0.449]) | 0.158 -> **0.186** (+0.028 [+0.014, +0.041]) |
| c-seed0 | 200 | 0.347 -> **0.787** (+0.440 [+0.399, +0.480]) | 0.158 -> **0.212** (+0.054 [+0.035, +0.073]) |
| c-seed0 | 300 | 0.347 -> **0.797** (+0.450 [+0.410, +0.489]) | 0.158 -> **0.184** (+0.026 [+0.012, +0.040]) |
| c-seed0 | 400 | 0.347 -> **0.775** (+0.428 [+0.387, +0.467]) | 0.158 -> **0.172** (+0.014 [-0.000, +0.028]) |
| c-seed1 | 100 | 0.347 -> **0.705** (+0.358 [+0.319, +0.396]) | 0.158 -> **0.188** (+0.030 [+0.018, +0.044]) |
| c-seed1 | 200 | 0.347 -> **0.765** (+0.418 [+0.376, +0.459]) | 0.158 -> **0.210** (+0.051 [+0.034, +0.069]) |
| c-seed1 | 300 | 0.347 -> **0.803** (+0.456 [+0.416, +0.497]) | 0.158 -> **0.200** (+0.042 [+0.026, +0.060]) |
| c-seed1 | 400 | 0.347 -> **0.842** (+0.494 [+0.453, +0.534]) | 0.158 -> **0.231** (+0.072 [+0.052, +0.094]) |
| c-seed1 | 500 | 0.347 -> **0.830** (+0.483 [+0.440, +0.523]) | 0.158 -> **0.199** (+0.040 [+0.024, +0.058]) |
| c-seed1 | 600 | 0.347 -> **0.842** (+0.494 [+0.452, +0.535]) | 0.158 -> **0.222** (+0.064 [+0.044, +0.086]) |
| c-seed1 | 700 | 0.347 -> **0.835** (+0.488 [+0.443, +0.531]) | 0.158 -> **0.215** (+0.056 [+0.037, +0.077]) |
| c-seed1 | 800 | 0.347 -> **0.836** (+0.489 [+0.445, +0.531]) | 0.158 -> **0.223** (+0.064 [+0.044, +0.085]) |

## Per cell, checkpoint 400 (2048 tokens)

| task | level | set | base | c-seed0 | c-seed1 |
|---|---:|---|---:|---:|---:|
| aliasing | 0 | train | 0.67 | 1.00 | 1.00 |
| aliasing | 1 | train | 0.47 | 1.00 | 0.99 |
| aliasing | 2 | train | 0.25 | 0.87 | 0.89 |
| aliasing | 3 | train | 0.08 | 0.85 | 0.96 |
| aliasing | 4 | OOD | 0.05 | 0.28 | 0.81 |
| anomaly_index | 0 | OOD | 0.78 | 0.62 | 0.74 |
| anomaly_index | 1 | train | 0.18 | 0.42 | 0.78 |
| anomaly_index | 2 | OOD | 0.05 | 0.03 | 0.03 |
| anomaly_index | 3 | OOD | 0.02 | 0.01 | 0.02 |
| anomaly_index | 4 | OOD | 0.03 | 0.03 | 0.04 |
| ar_yule_walker | 0 | train | 0.07 | 0.97 | 0.97 |
| ar_yule_walker | 1 | OOD | 0.01 | 0.00 | 0.35 |
| ar_yule_walker | 2 | OOD | 0.01 | 0.00 | 0.01 |
| ar_yule_walker | 3 | OOD | 0.00 | 0.00 | 0.00 |
| ar_yule_walker | 4 | OOD | 0.00 | 0.00 | 0.00 |
| convolution | 0 | OOD | 0.94 | 1.00 | 0.97 |
| convolution | 1 | OOD | 0.86 | 0.94 | 0.98 |
| convolution | 2 | train | 0.81 | 0.97 | 1.00 |
| convolution | 3 | train | 0.47 | 0.88 | 0.88 |
| convolution | 4 | OOD | 0.08 | 0.18 | 0.17 |
| dominant_frequency | 0 | train | 0.09 | 0.23 | 0.51 |
| dominant_frequency | 1 | train | 0.07 | 0.11 | 0.12 |
| dominant_frequency | 2 | OOD | 0.02 | 0.00 | 0.02 |
| dominant_frequency | 3 | OOD | 0.01 | 0.00 | 0.00 |
| dominant_frequency | 4 | OOD | 0.00 | 0.00 | 0.00 |
| iir_spectral_radius | 0 | train | 0.49 | 1.00 | 1.00 |
| iir_spectral_radius | 1 | train | 0.51 | 1.00 | 1.00 |
| iir_spectral_radius | 2 | OOD | 0.00 | 0.00 | 0.00 |
| iir_spectral_radius | 3 | OOD | 0.00 | 0.01 | 0.01 |
| iir_spectral_radius | 4 | OOD | 0.00 | 0.01 | 0.01 |

## Token budget: 2048 vs 4096 (checkpoint 400)

| task | level | model | 2048 | 4096 |
|---|---:|---|---:|---:|
| aliasing | 1 | base | 0.47 | 0.54 |
| aliasing | 1 | c-seed0 | 1.00 | 1.00 |
| aliasing | 1 | c-seed1 | 0.99 | 1.00 |
| aliasing | 4 | base | 0.05 | 0.04 |
| aliasing | 4 | c-seed0 | 0.28 | 0.84 |
| aliasing | 4 | c-seed1 | 0.81 | 0.80 |
| ar_yule_walker | 1 | base | 0.01 | 0.03 |
| ar_yule_walker | 1 | c-seed0 | 0.00 | 0.01 |
| ar_yule_walker | 1 | c-seed1 | 0.35 | 0.55 |
| ar_yule_walker | 4 | base | 0.00 | 0.00 |
| ar_yule_walker | 4 | c-seed0 | 0.00 | 0.00 |
| ar_yule_walker | 4 | c-seed1 | 0.00 | 0.00 |

## aliasing L4 at 2048 tokens: outcome of each completion

| model | n | correct | truncated | skipped decimation | other error |
|---|---:|---:|---:|---:|---:|
| base | 120 | 5% | 18% | 6% | 71% |
| c-seed0 @ 200 | 120 | 75% | 9% | 3% | 12% |
| c-seed0 @ 400 | 120 | 28% | 70% | 0% | 2% |
| c-seed1 @ 200 | 120 | 60% | 14% | 2% | 23% |
| c-seed1 @ 400 | 120 | 81% | 8% | 1% | 11% |
| c-seed1 @ 600 | 120 | 90% | 3% | 0% | 7% |
| c-seed1 @ 800 | 120 | 79% | 12% | 1% | 8% |

## Training logs (mean per block of 50 steps)

| run | steps | reward | mean length | truncated |
|---|---|---:|---:|---:|
| c-seed0 | 1-50 | 0.51 | 925 | 0.061 |
| c-seed0 | 51-100 | 0.67 | 978 | 0.051 |
| c-seed0 | 101-150 | 0.73 | 829 | 0.020 |
| c-seed0 | 151-200 | 0.76 | 845 | 0.021 |
| c-seed0 | 201-250 | 0.76 | 963 | 0.041 |
| c-seed0 | 251-300 | 0.76 | 1067 | 0.070 |
| c-seed0 | 301-350 | 0.78 | 944 | 0.027 |
| c-seed0 | 351-400 | 0.78 | 1029 | 0.063 |
| c-seed1 | 1-50 | 0.50 | 983 | 0.077 |
| c-seed1 | 51-100 | 0.65 | 989 | 0.065 |
| c-seed1 | 101-150 | 0.71 | 987 | 0.051 |
| c-seed1 | 151-200 | 0.74 | 991 | 0.040 |
| c-seed1 | 201-250 | 0.76 | 974 | 0.039 |
| c-seed1 | 251-300 | 0.79 | 1021 | 0.049 |
| c-seed1 | 301-350 | 0.80 | 945 | 0.028 |
| c-seed1 | 351-400 | 0.83 | 922 | 0.020 |
| c-seed1 | 401-450 | 0.82 | 935 | 0.028 |
| c-seed1 | 451-500 | 0.81 | 1038 | 0.050 |
| c-seed1 | 501-550 | 0.83 | 1038 | 0.036 |
| c-seed1 | 551-600 | 0.82 | 977 | 0.019 |
| c-seed1 | 601-650 | 0.84 | 1031 | 0.023 |
| c-seed1 | 651-700 | 0.82 | 1014 | 0.019 |
| c-seed1 | 701-750 | 0.83 | 1075 | 0.016 |
| c-seed1 | 751-800 | 0.84 | 1099 | 0.029 |

