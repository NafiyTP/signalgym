"""Answer extraction and strict numeric parsing.

Design goals (anti reward-hacking):
* Only the LAST <answer>...</answer> block is read (fallback: last \\boxed{...}).
* A scalar answer must contain exactly one number. Listing several candidates
  scores 0, so the model cannot hedge.
* A list answer must contain exactly the expected number of values.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Optional

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)
# a/b fractions first, then decimals / scientific notation
_NUM_RE = re.compile(
    r"[-+]?\d+\s*/\s*\d+(?!\s*[.\d])|[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
)


def _last_boxed(text: str) -> Optional[str]:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def extract_answer(response: Optional[str]) -> Optional[str]:
    """Return the content of the last <answer> block (or last \\boxed{}), else None."""
    if not response:
        return None
    blocks = _ANSWER_RE.findall(response)
    if blocks:
        return blocks[-1].strip()
    boxed = _last_boxed(response)
    return boxed.strip() if boxed is not None else None


def _normalize(text: str) -> str:
    # unicode minus signs, thousands separators written with thin spaces, LaTeX noise
    text = text.replace("\u2212", "-").replace("\u2013", "-")
    text = text.replace("\\,", "").replace("\\!", "").replace("$", "")
    text = re.sub(r"\\(?:text|mathrm)\{[^}]*\}", " ", text)  # drop \text{Hz}
    return text


def parse_numbers(text: Optional[str]) -> Optional[list[float]]:
    if text is None:
        return None
    out: list[float] = []
    for tok in _NUM_RE.findall(_normalize(text)):
        tok = tok.replace(" ", "")
        try:
            out.append(float(Fraction(tok)) if "/" in tok else float(tok))
        except (ValueError, ZeroDivisionError):
            return None
    return out


def parse_scalar(text: Optional[str]) -> Optional[float]:
    nums = parse_numbers(text)
    if nums is None or len(nums) != 1:
        return None
    return nums[0]


def parse_list(text: Optional[str], length: int) -> Optional[list[float]]:
    nums = parse_numbers(text)
    if nums is None or len(nums) != length:
        return None
    return nums


def close(pred: float, target: float, abs_tol: float = 0.0, rel_tol: float = 0.0) -> bool:
    return abs(pred - target) <= max(abs_tol, rel_tol * abs(target)) + 1e-12
