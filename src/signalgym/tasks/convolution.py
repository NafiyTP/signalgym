"""Convolution and impulse responses with exact integer answers.

Two sub-types: full linear convolution of two integer sequences (FIR), and the
first K samples of the impulse response of a recursive filter (IIR).

Level order follows the zero-shot accuracy measured on Qwen3-1.7B (non-thinking,
v0.2 calibration): IIR K=6 (0.93) > FIR 3x3 (0.86) > IIR K=8 (0.77) > FIR 4x5 (0.48)
> FIR 6x6 (0.03). Long exact convolutions are harder than short recursions.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..answers import parse_list
from ..core import Problem, Task, register
from ._util import fmt_list_answer, fmt_seq, nonzero_int, signed_term

_FIR = {1: (3, 3, 4), 3: (4, 5, 5), 4: (6, 6, 9)}  # len x, len h, max |value|
_IIR = {0: (6, 2), 2: (8, 3)}  # K samples, number of b coefficients


def _int_seq(rng: np.random.Generator, n: int, m: int) -> list[int]:
    s = [int(v) for v in rng.integers(-m, m + 1, size=n)]
    s[0], s[-1] = nonzero_int(rng, -m, m), nonzero_int(rng, -m, m)
    return s


def impulse_response(a: list[int], b: list[int], K: int) -> list[int]:
    """h[n] for y[n] = sum_k a[k] y[n-1-k] + sum_k b[k] x[n-k], x = delta."""
    h: list[int] = []
    for n in range(K):
        v = b[n] if n < len(b) else 0
        v += sum(a[k] * h[n - 1 - k] for k in range(len(a)) if n - 1 - k >= 0)
        h.append(v)
    return h


@register
class Convolution(Task):
    name = "convolution"
    description = "Linear convolution of integer sequences, or the impulse response of a recursive filter."

    def _generate(self, rng: np.random.Generator, level: int):
        if level in _FIR:
            nx, nh, m = _FIR[level]
            x, h = _int_seq(rng, nx, m), _int_seq(rng, nh, m)
            y = [int(v) for v in np.convolve(x, h)]
            body = (
                f"Let x[n] and h[n] be finite sequences, both starting at n = 0 and zero elsewhere:\n\n"
                f"x = {fmt_seq(x)}\n"
                f"h = {fmt_seq(h)}\n\n"
                f"Compute the full linear convolution y = x * h, i.e. y[n] = sum_k x[k] h[n-k], "
                f"for n = 0, ..., {len(y) - 1}."
            )
            fmt = f"the {len(y)} values y[0], ..., y[{len(y) - 1}] separated by commas, e.g. <answer>1, -3, 0, 2</answer>"
            meta = {"x": x, "h": h}
            return body, fmt_list_answer(y), fmt, meta

        K, nb = _IIR[level]
        while True:
            a = [nonzero_int(rng, -2, 2), int(rng.integers(-2, 3))]
            b = [nonzero_int(rng, -6, 6)] + [int(v) for v in rng.integers(-6, 7, size=nb - 1)]
            hres = impulse_response(a, b, K)
            if max(abs(v) for v in hres) <= 2000 and sum(v != 0 for v in hres) >= K - 1:
                break
        terms = [(ak, f"y[n-{k + 1}]") for k, ak in enumerate(a)]
        terms += [(bk, "x[n]" if k == 0 else f"x[n-{k}]") for k, bk in enumerate(b)]
        terms = [(c, v) for c, v in terms if c != 0]
        eq = "y[n] = " + "".join(signed_term(c, v, 0, first=(i == 0)) for i, (c, v) in enumerate(terms))
        body = (
            f"A causal discrete-time system, initially at rest (y[n] = x[n] = 0 for n < 0), "
            f"is defined by\n\n{eq}\n\n"
            f"Compute the first {K} samples h[0], ..., h[{K - 1}] of its impulse response "
            f"(the output when x[n] is the unit impulse: x[0] = 1 and x[n] = 0 otherwise)."
        )
        fmt = f"the {K} integers separated by commas, e.g. <answer>1, -3, 0, 2</answer>"
        meta = {"a": a, "b": b}
        return body, fmt_list_answer(hres), fmt, meta

    def score_text(self, answer_text: Optional[str], problem: Problem) -> float:
        target = [int(v) for v in problem.answer.split(",")]
        vals = parse_list(answer_text, len(target))
        if vals is None:
            return 0.0
        return float(all(abs(v - t) < 1e-6 for v, t in zip(vals, target)))
