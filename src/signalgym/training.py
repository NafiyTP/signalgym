"""Building blocks for RL training with TRL: datasets of problems and reward functions.

Kept free of torch / TRL imports so it can be unit-tested anywhere.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Any, Callable, Optional

from .core import Problem, create_dataset, get_task
from .evaluation import score_output

# Cells with learning signal for Qwen3-1.7B, non-thinking, 2048 tokens
# (zero-shot pass@1 roughly in [0.05, 0.8], see v0.2 calibration).
DEFAULT_TRAIN_CELLS = (
    "aliasing:0-3,convolution:2-3,iir_spectral_radius:0-1,"
    "anomaly_index:1,dominant_frequency:0-1,ar_yule_walker:0"
)


def parse_cells(spec: str) -> list[tuple[str, int]]:
    """'aliasing:0-3,convolution:2,4' -> [(aliasing,0),...,(aliasing,3),(convolution,2),(convolution,4)]."""
    cells: list[tuple[str, int]] = []
    task = None
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if ":" in part:
            task, part = part.split(":", 1)
            get_task(task)  # validate
        if task is None:
            raise ValueError(f"bad cell spec: {spec!r}")
        if "-" in part:
            lo, hi = (int(v) for v in part.split("-"))
            cells += [(task, lvl) for lvl in range(lo, hi + 1)]
        else:
            cells.append((task, int(part)))
    return cells


EVAL_SEED = 10_000
EVAL_GUARD_N = 200  # never train on any of the first 200 eval problems of a cell


def build_rows(
    cells: list[tuple[str, int]], size: int, seed: int, verbose: bool = False
) -> list[dict[str, Any]]:
    """Uniform mixture over cells; one row per problem, in TRL conversational format.

    Guarantees: no duplicate question within a cell, and no question that belongs to
    the evaluation set (seed EVAL_SEED). If a cell has fewer unique problems than
    requested (small problem space), its unique problems are repeated and a warning
    is printed.
    """
    per_cell = -(-size // len(cells))  # ceil
    rows = []
    for k, (task, level) in enumerate(cells):
        banned = {p.question for p in create_dataset(task, EVAL_GUARD_N, seed=EVAL_SEED, level=level)}
        seen: set[str] = set()
        uniq = []
        pool = create_dataset(task, 3 * per_cell, seed=seed * 1000 + k, level=level)
        for p in pool:
            if p.question in banned or p.question in seen:
                continue
            seen.add(p.question)
            uniq.append(p)
            if len(uniq) == per_cell:
                break
        if len(uniq) < per_cell:
            print(f"warning: {task} L{level}: only {len(uniq)} unique problems for {per_cell} requested; repeating")
        elif verbose:
            print(f"{task} L{level}: {len(uniq)} unique problems")
        for i in range(per_cell):
            p = uniq[i % len(uniq)]
            rows.append({
                "prompt": [{"role": "user", "content": p.question}],
                "answer": p.answer,
                "task": task,
                "level": level,
                "meta": json.dumps(p.metadata),
            })
    random.Random(seed).shuffle(rows)
    return rows[:size]


def _text(completion: Any) -> str:
    if isinstance(completion, list):  # conversational: [{"role": "assistant", "content": ...}]
        return "".join(m.get("content", "") for m in completion if m.get("role") == "assistant")
    return completion


def make_correctness_reward(thinking: bool = False) -> Callable[..., list[float]]:
    """Binary reward from the task verifier. Also logs per-task accuracy and format rate."""

    def signalgym_correct(prompts, completions, answer, task, meta, log_metric: Optional[Callable] = None,
                          **kwargs) -> list[float]:
        rewards, per_task, fmt = [], defaultdict(list), []
        for comp, ans, t, m in zip(completions, answer, task, meta):
            p = Problem(question="", answer=ans, metadata=json.loads(m))
            res = score_output(_text(comp), p, thinking=thinking)
            rewards.append(float(res["correct"]))
            per_task[t].append(rewards[-1])
            fmt.append(float(res["has_answer"]))
        if log_metric is not None:
            for t, vals in per_task.items():
                log_metric(f"acc/{t}", sum(vals) / len(vals))
            log_metric("format_ok", sum(fmt) / len(fmt))
        return rewards

    return signalgym_correct
