"""AR(p) parameter recovery from autocorrelations / autocovariances (Yule-Walker)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..answers import close, parse_list
from ..core import Problem, Task, register
from ._util import fmt_list_answer, fmt_num

# level -> (order p, given autocovariances + ask noise variance?)
_LEVELS = {0: (1, True), 1: (2, False), 2: (2, True), 3: (3, False), 4: (3, True)}


def acov(phi: np.ndarray, sigma2: float, max_lag: int) -> np.ndarray:
    """Exact autocovariances gamma(0..max_lag) of a causal AR(p) process.

    Solves gamma(k) - sum_i phi_i gamma(|k - i|) = sigma2 * [k == 0] for k = 0..p,
    then extends with the recursion gamma(k) = sum_i phi_i gamma(k - i).
    """
    p = len(phi)
    A = np.zeros((p + 1, p + 1))
    for k in range(p + 1):
        A[k, k] += 1.0
        for i in range(1, p + 1):
            A[k, abs(k - i)] -= phi[i - 1]
    rhs = np.zeros(p + 1)
    rhs[0] = sigma2
    g = list(np.linalg.solve(A, rhs))
    for k in range(p + 1, max_lag + 1):
        g.append(sum(phi[i - 1] * g[k - i] for i in range(1, p + 1)))
    return np.array(g[: max_lag + 1])


def yule_walker(gamma: np.ndarray, p: int) -> tuple[np.ndarray, float]:
    R = np.array([[gamma[abs(i - j)] for j in range(p)] for i in range(p)])
    phi = np.linalg.solve(R, gamma[1 : p + 1])
    sigma2 = float(gamma[0] - phi @ gamma[1 : p + 1])
    return phi, sigma2


@register
class ARYuleWalker(Task):
    name = "ar_yule_walker"
    description = "Recover AR(p) coefficients (and noise variance) from autocorrelations or autocovariances."

    def _generate(self, rng: np.random.Generator, level: int):
        p, with_var = _LEVELS[level]
        while True:
            phi = np.round(rng.uniform(-0.9, 0.9, size=p), 2)
            if np.any(np.abs(phi) < (0.3 if p == 1 else 0.05)):
                continue
            if np.max(np.abs(np.roots(np.concatenate([[1.0], -phi])))) > 0.93:
                continue  # keep the process clearly stationary
            sigma2 = round(float(rng.uniform(0.5, 4.0)), 2) if with_var else 1.0
            g = acov(phi, sigma2, p)
            shown = np.round(g, 4) if with_var else np.round(g / g[0], 4)
            if with_var and shown[0] > 99:
                continue
            phi_hat, s2_hat = yule_walker(shown, p)
            if np.max(np.abs(phi_hat - phi)) < 0.003:
                break

        coeffs = " + ".join(f"φ{i + 1} X_(t-{i + 1})" for i in range(p))
        if with_var:
            given = "\n".join(f"γ({k}) = {fmt_num(v, 4)}" for k, v in enumerate(shown))
            what = "autocovariances γ(k) = Cov(X_t, X_(t-k))"
            ask = f"Find φ1, ..., φ{p} and the noise variance σ²"
            target = list(phi_hat) + [s2_hat]
            fmt = (f"{p + 1} numbers φ1, ..., φ{p}, σ² separated by commas, "
                   f"rounded to 3 decimals, e.g. <answer>" + ", ".join(["0.512"] * p) + ", 1.250</answer>")
        else:
            given = "\n".join(f"ρ({k}) = {fmt_num(v, 4)}" for k, v in enumerate(shown))
            what = "autocorrelations ρ(k) = Corr(X_t, X_(t-k))"
            ask = f"Find φ1, ..., φ{p}" if p > 1 else "Find φ1"
            target = list(phi_hat)
            fmt = (f"{p} number(s) separated by commas, rounded to 3 decimals, e.g. <answer>"
                   + ", ".join(["0.512"] * p) + "</answer>")
        body = (
            f"A zero-mean stationary autoregressive process of order {p} satisfies\n\n"
            f"X_t = {coeffs} + ε_t,\n\n"
            f"where ε_t is white noise with variance σ², uncorrelated with past values of X. "
            f"Its {what} are:\n\n{given}\n\n{ask}."
        )
        meta = {"order": p, "phi_true": phi.tolist(), "sigma2_true": sigma2, "given": shown.tolist(),
                "with_variance": with_var}
        return body, fmt_list_answer(target, 3), fmt, meta

    def score_text(self, answer_text: Optional[str], problem: Problem) -> float:
        target = [float(v) for v in problem.answer.split(",")]
        vals = parse_list(answer_text, len(target))
        if vals is None:
            return 0.0
        p = problem.metadata["order"]
        ok = all(close(v, t, abs_tol=0.01) for v, t in zip(vals[:p], target[:p]))
        if problem.metadata["with_variance"]:
            ok = ok and close(vals[p], target[p], abs_tol=0.01, rel_tol=0.02)
        return float(ok)
