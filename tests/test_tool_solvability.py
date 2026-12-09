"""The cells at ~0 without a tool are solvable in a few lines of numpy/scipy from the problem text alone.

For iir_spectral_radius, dominant_frequency and ar_yule_walker (all levels, in particular
L2-4), we read the numbers from the question string only (as the model would copy them),
build the short program a model could write, run it, and score the printed result with
the task verifier. Every eval problem tested must be solved. A few problems per hard cell
also go through the real sandbox, to check the snippets run under its restrictions.
"""

import contextlib
import io
import re

import numpy as np
import pytest

import signalgym as sg
from signalgym.tools import run_python

EVAL_SEED = 10_000
N_INPROC = 50  # problems per cell, solved in-process
N_SANDBOX = 2  # problems per hard cell, solved through the sandbox


# --- what a model would write: copy the numbers from the question into a short program

def snippet_iir(q: str) -> str:
    rhs = re.search(r"y\[n\] = (.*?) \+ x\[n\]", q).group(1)
    coefs = {}
    for sign, mag, lag in re.findall(r"(-?|[+-] )\s*([\d.]*)\s*y\[n-(\d+)\]", rhs):
        val = float(mag) if mag else 1.0
        coefs[int(lag)] = -val if sign.strip() == "-" else val
    a = [coefs[k] for k in range(1, max(coefs) + 1)]
    return (f"a = {a}\n"
            "poles = np.roots([1] + [-c for c in a])\n"
            "print(f'{np.max(np.abs(poles)):.3f}')")


def snippet_dominant(q: str) -> str:
    fs = int(re.search(r"fs = (\d+) Hz", q).group(1))
    x = re.search(r"x = (\[.*?\])", q).group(1)
    return (f"x = np.array({x})\nfs = {fs}\nN = len(x)\n"
            "X = np.fft.rfft(x)\n"
            "k = int(np.argmax(np.abs(X[1:N // 2]))) + 1\n"
            "print(f'{k * fs // N}, {2 * abs(X[k]) / N:.1f}')")


def snippet_ar(q: str) -> str:
    vals = [float(v) for v in re.findall(r"[γρ]\(\d+\) = (-?[\d.]+)", q)]
    p = len(vals) - 1
    with_var = "σ²." in q.split("Find", 1)[1].split("\n")[0]
    tail = "print(', '.join(f'{v:.3f}' for v in list(phi) + [g[0] - phi @ g[1:p + 1]]))" if with_var else \
        "print(', '.join(f'{v:.3f}' for v in phi))"
    return (f"from scipy.linalg import solve_toeplitz\n"
            f"g = np.array({vals})\np = {p}\n"
            "phi = solve_toeplitz(g[:p], g[1:p + 1])\n" + tail)


SNIPPETS = {"iir_spectral_radius": snippet_iir, "dominant_frequency": snippet_dominant,
            "ar_yule_walker": snippet_ar}
HARD_CELLS = [("iir_spectral_radius", l) for l in (2, 3, 4)] + \
             [("dominant_frequency", l) for l in (2, 3, 4)] + [("ar_yule_walker", l) for l in (2, 3, 4)]


def run_inproc(code: str) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {"np": np})
    return buf.getvalue().strip()


@pytest.mark.parametrize("task", sorted(SNIPPETS))
@pytest.mark.parametrize("level", range(5))
def test_reference_solution_from_question_text(task, level):
    for p in sg.create_dataset(task, N_INPROC, seed=EVAL_SEED, level=level):
        out = run_inproc(SNIPPETS[task](p.question))
        assert sg.score(f"<answer>{out}</answer>", p) == 1.0, (p.question, out, p.answer)


@pytest.mark.parametrize("task,level", HARD_CELLS)
def test_reference_solution_in_sandbox(task, level):
    for p in sg.create_dataset(task, N_SANDBOX, seed=EVAL_SEED, level=level):
        res = run_python(SNIPPETS[task](p.question))
        assert not res.error, res.output
        assert sg.score(f"<answer>{res.output}</answer>", p) == 1.0, (res.output, p.answer)
