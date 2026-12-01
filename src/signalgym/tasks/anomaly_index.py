"""Anomaly localisation in a short structured time series.

Higher levels are built so that the naive heuristic "the most extreme value is
the anomaly" fails: the anomaly is smaller than the seasonal swing (level 2-3)
or is a contextual anomaly whose value stays inside the normal range (level 4).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..answers import parse_scalar
from ..core import Problem, Task, register
from ._util import fmt_seq

# level -> (N, trend, seasonal, noise std, anomaly kind)
_LEVELS = {
    0: (20, False, False, 0.0, "spike"),
    1: (30, True, False, 0.2, "spike"),
    2: (40, False, True, 0.2, "spike"),
    3: (50, True, True, 0.3, "spike"),
    4: (60, True, True, 0.3, "contextual"),
}


@register
class AnomalyIndex(Task):
    name = "anomaly_index"
    description = "Index of the single anomalous time step in a series with trend / seasonality / noise."

    def _generate(self, rng: np.random.Generator, level: int):
        N, trend, seasonal, noise, kind = _LEVELS[level]
        t = np.arange(N)
        while True:
            base = np.full(N, round(float(rng.uniform(-5, 5)), 1))
            if trend:
                base = base + round(float(rng.uniform(-0.3, 0.3)), 2) * t
            P, amp = None, 0.0
            seas = np.zeros(N)
            if seasonal:
                P = int(rng.integers(5, 11))
                amp = round(float(rng.uniform(3, 6)), 1)
                seas = amp * np.sin(2 * np.pi * t / P + float(rng.uniform(0, 2 * np.pi)))
                base = base + seas
            x = base + noise * rng.standard_normal(N)
            t_star = int(rng.integers(2, N - 2))
            if kind == "spike":
                lo, hi = {0: (3, 6), 1: (2, 4), 2: (2, 3), 3: (1.6, 2.5)}[level]
                x[t_star] += float(rng.choice([-1, 1]) * rng.uniform(lo, hi))
            else:
                # contextual anomaly: the seasonal component has the wrong sign at t*,
                # so the value stays inside the normal range of the series
                if abs(seas[t_star]) < 0.75 * amp:
                    continue
                x[t_star] -= 2 * seas[t_star]
            x = np.round(x, 2)

            resid = np.abs(x - base)
            order = np.argsort(resid)[::-1]
            if int(order[0]) != t_star or resid[order[1]] > 0.4 * resid[order[0]]:
                continue
            if level >= 2:
                med = np.median(x)
                if int(np.argmax(np.abs(x - med))) == t_star:
                    continue  # reject instances solvable by the "most extreme value" heuristic
            break

        parts = []
        if trend:
            parts.append("a linear trend")
        if seasonal:
            parts.append("a periodic (seasonal) component")
        if noise > 0:
            parts.append("small random noise")
        pattern = " plus ".join(parts) if parts else "a constant level"
        body = (
            f"The following time series has N = {N} values, indexed t = 0, ..., {N - 1}. "
            f"It follows a regular pattern ({pattern}) except at exactly one time step, "
            f"where an anomaly occurs.\n\nx = {fmt_seq(x, 2)}\n\n"
            f"At which index t does the anomaly occur?"
        )
        fmt = "a single integer index (0-based), e.g. <answer>17</answer>"
        meta = {"N": N, "period": P, "kind": kind, "t_star": t_star}
        return body, str(t_star), fmt, meta

    def score_text(self, answer_text: Optional[str], problem: Problem) -> float:
        v = parse_scalar(answer_text)
        return float(v is not None and v == float(problem.answer))
