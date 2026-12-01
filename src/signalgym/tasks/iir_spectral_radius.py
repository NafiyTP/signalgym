"""IIR spectral radius: largest pole magnitude of a recursive filter.

Stability is decided by this number (< 1 stable), but asking for the number
rather than yes/no avoids a 50% guess rate.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..answers import close, parse_scalar
from ..core import Problem, Task, register
from ._util import fmt_num, signed_term


def _poles(rng: np.random.Generator, level: int) -> np.ndarray:
    r_max = float(rng.uniform(0.2, 1.4))

    def small() -> float:
        return float(rng.uniform(0.1, 0.85 * r_max))

    def real(r: float) -> list[complex]:
        return [complex(r * rng.choice([-1, 1]))]

    def pair(r: float) -> list[complex]:
        th = float(rng.uniform(0.2, np.pi - 0.2))
        z = r * np.exp(1j * th)
        return [z, np.conj(z)]

    if level == 0:  # order 2, complex pair: |z| = sqrt(-a2)
        p = pair(r_max)
    elif level == 1:  # order 2, real or complex
        p = pair(r_max) if rng.random() < 0.5 else real(r_max) + real(small())
    elif level == 2:  # order 3
        p = pair(r_max) + real(small()) if rng.random() < 0.5 else real(r_max) + pair(small())
    elif level == 3:  # order 4
        p = pair(r_max) + pair(small()) if rng.random() < 0.5 else pair(r_max) + real(small()) + real(small())
    else:  # order 6: hopeless by hand, a tool (numpy.roots) makes it trivial
        p = pair(r_max) + pair(small()) + pair(small())
    return np.array(p)


@register
class IIRSpectralRadius(Task):
    name = "iir_spectral_radius"
    description = "Largest pole magnitude of an all-pole recursive (IIR) filter."

    def _generate(self, rng: np.random.Generator, level: int):
        while True:
            poles = _poles(rng, level)
            c = np.real(np.poly(poles))  # z^p + c1 z^{p-1} + ... + cp
            a = np.round(-c[1:], 3)  # y[n] = a1 y[n-1] + ... + ap y[n-p] + x[n]
            if np.any(np.abs(a) < 1e-3):
                continue
            radius = float(np.max(np.abs(np.roots(np.concatenate([[1.0], -a])))))
            # stay away from the 3-decimal rounding boundary and from |pole| = 1
            if abs(radius * 1000 - round(radius * 1000)) > 0.4 or abs(radius - 1) < 0.01:
                continue
            break

        p = len(a)
        rhs = "".join(signed_term(ak, f"y[n-{k + 1}]", 3, first=(k == 0)) for k, ak in enumerate(a))
        body = (
            f"A causal discrete-time LTI system is defined by the difference equation\n\n"
            f"y[n] = {rhs} + x[n]\n\n"
            f"Its poles are the roots of the characteristic polynomial of this recursion "
            f"(order {p}). Compute the spectral radius of the system, i.e. the largest "
            f"magnitude |z| among its poles, rounded to 3 decimals."
        )
        fmt = "a single number with 3 decimals, e.g. <answer>0.874</answer>"
        meta = {"order": p, "coefficients": a.tolist(), "stable": radius < 1}
        return body, fmt_num(radius, 3), fmt, meta

    def score_text(self, answer_text: Optional[str], problem: Problem) -> float:
        v = parse_scalar(answer_text)
        return float(v is not None and close(v, float(problem.answer), abs_tol=0.005))
