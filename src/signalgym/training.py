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


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def is_truncated(ids: Optional[list[int]], max_completion_length: Optional[int],
                 eos_token_ids: Optional[set[int]] = None) -> bool:
    """A completion is truncated if it does not end with an end-of-turn token (or, without
    the token ids of the tokenizer, if it used the whole budget)."""
    if ids is None or len(ids) == 0:
        return False
    if eos_token_ids:
        return ids[-1] not in eos_token_ids
    return max_completion_length is not None and len(ids) >= max_completion_length


def log_cell_stats(log_metric: Callable[[str, float], None], cells: list[str],
                   stats: dict[str, list[float]]) -> None:
    """Log the mean of every statistic per cell (`cell/<task>_L<level>/<stat>`) and overall (`all/<stat>`).

    `cells[i]` is the cell of completion i, `stats[name][i]` its value.
    """
    by_cell: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(cells):
        by_cell[c].append(i)
    for name, vals in stats.items():
        for c, idx in by_cell.items():
            log_metric(f"cell/{c}/{name}", _mean([vals[i] for i in idx]))
        log_metric(f"all/{name}", _mean(vals))


def make_correctness_reward(thinking: bool = False, tool: bool = False,
                            max_completion_length: Optional[int] = None,
                            eos_token_ids: Optional[set[int]] = None) -> Callable[..., list[float]]:
    """Binary reward from the task verifier.

    Logs per-task accuracy and format rate, and per cell (task, level): accuracy, mean
    completion length, truncation rate. With `tool=True`, the completion is scored on the
    model-written text only (code and tool-output blocks removed, see
    `signalgym.multiturn.score_tool_output`), and the tool statistics returned by the
    rollout (`tool_calls`, `tool_errors`, ...) are logged per cell as well.
    """
    if tool:
        from .multiturn import score_tool_output

    def signalgym_correct(prompts, completions, answer, task, meta, log_metric: Optional[Callable] = None,
                          completion_ids=None, level=None, **kwargs) -> list[float]:
        rewards, per_task, fmt = [], defaultdict(list), []
        for comp, ans, t, m in zip(completions, answer, task, meta):
            p = Problem(question="", answer=ans, metadata=json.loads(m))
            text = _text(comp)
            res = score_tool_output(text, p) if tool else score_output(text, p, thinking=thinking)
            rewards.append(float(res["correct"]))
            per_task[t].append(rewards[-1])
            fmt.append(float(res["has_answer"]))
        if log_metric is not None:
            for t, vals in per_task.items():
                log_metric(f"acc/{t}", sum(vals) / len(vals))
            log_metric("format_ok", sum(fmt) / len(fmt))
            levels = level if level is not None else [json.loads(m).get("level", -1) for m in meta]
            cells = [f"{t}_L{lv}" for t, lv in zip(task, levels)]
            stats: dict[str, list[float]] = {"acc": rewards, "format_ok": fmt}
            if completion_ids is not None:
                stats["length"] = [float(len(ids)) for ids in completion_ids]
                stats["truncated"] = [float(is_truncated(ids, max_completion_length, eos_token_ids))
                                      for ids in completion_ids]
            if tool:
                for key in TOOL_STATS:
                    if key in kwargs and kwargs[key] is not None:
                        stats[key] = [float(v) for v in kwargs[key]]
                if "tool_calls" in kwargs and kwargs["tool_calls"] is not None:
                    stats["called"] = [float(v > 0) for v in kwargs["tool_calls"]]
                if kwargs.get("tool_observations") is not None:  # model wrote an <output> block itself
                    stats["fake_output"] = [float(_text(c).count("<output>") > n)
                                            for c, n in zip(completions, kwargs["tool_observations"])]
            log_cell_stats(log_metric, cells, stats)
        return rewards

    return signalgym_correct


TOOL_STATS = ("tool_calls", "tool_errors", "tool_timeouts", "tool_calls_refused", "model_tokens")


def overlong_penalty(length: int, max_len: int, cache: int) -> float:
    """DAPO soft overlong punishment (Yu et al., 2025, eq. 13).

    0 up to `max_len - cache` tokens, then linear down to -1 at `max_len`, -1 beyond.
    """
    if cache <= 0:
        return -1.0 if length > max_len else 0.0
    start = max_len - cache
    if length <= start:
        return 0.0
    if length <= max_len:
        return (start - length) / cache
    return -1.0


def make_overlong_penalty(max_len: int, cache: int, factor: float = 1.0,
                          eos_token_ids: Optional[set[int]] = None) -> Callable[..., list[float]]:
    """Reward function adding `factor * overlong_penalty(len)` to the verifier reward.

    Length is the number of completion tokens (for the tool condition, model and tool tokens:
    the budget is on the total). Logs the mean penalty and the fraction penalised.
    """

    def overlong(prompts, completions, completion_ids=None, log_metric: Optional[Callable] = None,
                 **kwargs) -> list[float]:
        if completion_ids is None:
            raise ValueError("overlong penalty needs completion_ids (TRL >= 1.0 passes them)")
        pens = [factor * overlong_penalty(len(ids), max_len, cache) for ids in completion_ids]
        if log_metric is not None:
            log_metric("overlong/penalty_mean", _mean(pens))
            log_metric("overlong/penalised_frac", _mean([float(p < 0) for p in pens]))
        return pens

    return overlong


def build_tool_rows(cells: list[tuple[str, int]], size: int, seed: int,
                    system_prompt: Optional[str] = None, verbose: bool = False) -> list[dict[str, Any]]:
    """Same rows as `build_rows` (same problems, same guards), with the tool system prompt first."""
    from .multiturn import TOOL_SYSTEM_PROMPT

    sp = system_prompt or TOOL_SYSTEM_PROMPT
    rows = build_rows(cells, size, seed, verbose=verbose)
    for r in rows:
        r["prompt"] = [{"role": "system", "content": sp}] + r["prompt"]
    return rows
