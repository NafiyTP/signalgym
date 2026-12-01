from __future__ import annotations

from typing import Iterable

import numpy as np


def fmt_num(x: float, decimals: int) -> str:
    s = f"{x:.{decimals}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s


def fmt_seq(xs: Iterable[float], decimals: int = 0) -> str:
    return "[" + ", ".join(fmt_num(float(x), decimals) for x in xs) + "]"


def fmt_list_answer(xs: Iterable[float], decimals: int = 0) -> str:
    return ", ".join(fmt_num(float(x), decimals) for x in xs)


def signed_term(coef: float, var: str, decimals: int, first: bool = False) -> str:
    """Render ' + 0.5 y[n-1]' / ' - 0.5 y[n-1]' (or the first term without leading +)."""
    mag = fmt_num(abs(coef), decimals)
    mag = "" if mag == "1" else mag + " "
    var = var.lstrip()
    if first:
        return f"{'-' if coef < 0 else ''}{mag}{var}"
    return f" {'-' if coef < 0 else '+'} {mag}{var}"


def nonzero_int(rng: np.random.Generator, lo: int, hi: int) -> int:
    while True:
        v = int(rng.integers(lo, hi + 1))
        if v != 0:
            return v
