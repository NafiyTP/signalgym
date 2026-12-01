"""Dominant sinusoid: frequency AND amplitude of the strongest component of a short noisy signal.

Requires a DFT (by hand, or with a tool). Asking for the amplitude as well as the
frequency keeps the answer space large (frequency alone is a choice among N/2 bins).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..answers import close, parse_list
from ..core import Problem, Task, register
from ._util import fmt_num, fmt_seq

# level -> (N, number of sinusoids, noise std, with DC offset)
_LEVELS = {
    0: (8, 1, 0.0, False),
    1: (16, 1, 0.1, False),
    2: (16, 2, 0.1, False),
    3: (32, 3, 0.2, True),
    4: (64, 3, 0.3, True),
}


@register
class DominantFrequency(Task):
    name = "dominant_frequency"
    description = "Frequency (Hz) and amplitude of the strongest sinusoid in a short sampled signal."

    def _generate(self, rng: np.random.Generator, level: int):
        N, K, noise, dc = _LEVELS[level]
        n = np.arange(N)
        while True:
            fs = N * int(rng.choice([1, 2, 5, 10, 25]))
            bins = rng.choice(np.arange(1, N // 2), size=K, replace=False)
            A0 = round(float(rng.uniform(2.0, 9.0)), 1)
            amps = [A0] + [round(float(rng.uniform(0.5, A0 / 1.6)), 1) for _ in range(K - 1)]
            phases = rng.uniform(0, 2 * np.pi, size=K)
            offset = round(float(rng.uniform(-3, 3)), 1) if dc else 0.0
            x = offset + sum(a * np.cos(2 * np.pi * k * n / N + p) for a, k, p in zip(amps, bins, phases))
            x = np.round(x + noise * rng.standard_normal(N), 2)

            # check the answer is unambiguous on the rounded, noisy samples
            est = 2 * np.abs(np.fft.rfft(x)) / N
            est_ac = est[1 : N // 2]
            order = np.argsort(est_ac)[::-1]
            k_hat = int(order[0]) + 1
            if k_hat != int(bins[0]):
                continue
            if K > 1 and est_ac[order[1]] > 0.8 * est_ac[order[0]]:
                continue
            if abs(est[k_hat] - A0) > 0.04 * A0:
                continue
            break

        f0 = int(bins[0]) * fs // N
        comp = "a single sinusoid" if K == 1 else f"a sum of {K} sinusoids with different frequencies"
        extra = " plus a constant offset" if dc else ""
        noisy = " and a small amount of additive noise" if noise > 0 else ""
        body = (
            f"A real signal is {comp}{extra}{noisy}. It is sampled at fs = {fs} Hz, "
            f"giving N = {N} samples x[0], ..., x[{N - 1}]:\n\n"
            f"x = {fmt_seq(x, 2)}\n\n"
            f"Every sinusoid has a frequency that is an exact multiple of fs/N = {fs // N} Hz "
            f"and lies strictly between 0 and fs/2. Find the frequency (in Hz) and the amplitude "
            f"of the sinusoid with the largest amplitude (ignore any constant offset)."
        )
        fmt = "frequency, amplitude separated by a comma, e.g. <answer>30, 4.2</answer>"
        answer = f"{f0}, {fmt_num(A0, 1)}"
        meta = {"fs": fs, "N": N, "bin_hz": fs // N, "freqs_hz": [int(b) * fs // N for b in bins],
                "amplitudes": amps, "offset": offset, "noise_std": noise}
        return body, answer, fmt, meta

    def score_text(self, answer_text: Optional[str], problem: Problem) -> float:
        vals = parse_list(answer_text, 2)
        if vals is None:
            return 0.0
        f_true, a_true = (float(v) for v in problem.answer.split(","))
        half_bin = problem.metadata["bin_hz"] / 2
        ok_f = close(vals[0], f_true, abs_tol=half_bin - 1e-9)
        ok_a = close(vals[1], a_true, rel_tol=0.10)
        return float(ok_f and ok_a)
