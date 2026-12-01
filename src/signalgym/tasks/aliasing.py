"""Aliasing: apparent frequency of sampled (and possibly mixed / decimated) tones.

Pure reasoning task: no heavy arithmetic, but the model must apply the folding
rule correctly, including through mixing and decimation stages.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..answers import close, parse_list, parse_scalar
from ..core import Problem, Task, register
from ._util import fmt_list_answer


def fold(f: int, fs: int) -> int:
    """Apparent frequency in [0, fs/2] of a real tone at f Hz sampled at fs Hz."""
    r = f % fs
    return min(r, fs - r)


def _ok(f_app: int, fs: int) -> bool:
    # avoid degenerate answers (DC / Nyquist), which are also easy guesses
    return 0 < f_app and 2 * f_app != fs


@register
class Aliasing(Task):
    name = "aliasing"
    description = "Apparent frequency of tones after sampling, mixing and decimation without anti-aliasing."

    def _generate(self, rng: np.random.Generator, level: int):
        while True:
            if level == 0:
                fs = int(rng.integers(10, 101)) * 10
                f0 = int(rng.integers(fs // 2 + 1, 3 * fs))
                M, fc = 1, None
            elif level == 1:
                fs = int(rng.integers(37, 1000))
                f0 = int(rng.integers(fs, 20 * fs))
                M, fc = 1, None
            elif level == 2:
                M = int(rng.integers(2, 6))
                fs = int(rng.integers(50, 501)) * M
                f0 = int(rng.integers(fs // 4, 10 * fs))
                fc = None
            else:
                M = 1 if level == 3 else int(rng.integers(2, 5))
                fs = int(rng.integers(50, 501)) * M
                f0 = int(rng.integers(fs // 4, 8 * fs))
                fc = int(rng.integers(fs // 8, 4 * fs))
                if fc == f0:
                    continue

            fs_eff = fs // M
            if fc is None:
                ans = [fold(f0, fs_eff)]
            else:
                ans = sorted({fold(f0 + fc, fs_eff), fold(abs(f0 - fc), fs_eff)})
                if len(ans) != 2:
                    continue
            if all(_ok(a, fs_eff) for a in ans):
                break

        if fc is None:
            src = f"The continuous-time signal x(t) = cos(2π·{f0}·t) (t in seconds)"
        else:
            src = (
                f"The continuous-time signal x(t) = cos(2π·{f0}·t) is multiplied by "
                f"a carrier c(t) = cos(2π·{fc}·t) (t in seconds). The product"
            )
        chain = f" is sampled at fs = {fs} Hz with no anti-aliasing filter."
        if M > 1:
            chain += (
                f" The resulting sequence is then downsampled by a factor {M} "
                f"(every {M}th sample is kept), again without any filtering."
            )
        rate = f"{fs} Hz" if M == 1 else f"the final sampling rate {fs_eff} Hz"
        if len(ans) == 1:
            ask = (
                f"\n\nThe final discrete-time sequence is identical to samples of a single real "
                f"sinusoid whose frequency f_a lies in [0, f_s/2], where f_s is {rate}. "
                f"What is f_a in Hz?"
            )
            fmt = "a single integer (Hz), e.g. <answer>123</answer>"
        else:
            ask = (
                f"\n\nThe final discrete-time sequence is a sum of two real sinusoids. Express each "
                f"one by its apparent frequency in [0, f_s/2], where f_s is {rate}. "
                f"What are these two apparent frequencies in Hz?"
            )
            fmt = "two integers in increasing order separated by a comma, e.g. <answer>40, 125</answer>"

        meta = {"fs": fs, "f0": f0, "carrier": fc, "decimation": M, "fs_eff": fs_eff}
        return src + chain + ask, fmt_list_answer(ans), fmt, meta

    def score_text(self, answer_text: Optional[str], problem: Problem) -> float:
        target = [float(x) for x in problem.answer.split(",")]
        if len(target) == 1:
            v = parse_scalar(answer_text)
            return float(v is not None and close(v, target[0], abs_tol=0.01))
        vals = parse_list(answer_text, len(target))
        if vals is None:
            return 0.0
        return float(all(close(a, b, abs_tol=0.01) for a, b in zip(sorted(vals), target)))
