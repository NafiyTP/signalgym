"""Evaluation helpers: scoring of chat-model outputs and aggregation with bootstrap CIs."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from .answers import extract_answer
from .core import Problem, get_task


def final_text(output: str, thinking: bool) -> Optional[str]:
    """Part of the output that counts as the final answer.

    With thinking models, only the text after </think> is scored. If the model never
    closed its thinking block (truncated), there is no final answer.
    """
    if "</think>" in output:
        return output.rsplit("</think>", 1)[1]
    return None if thinking else output


def score_output(output: str, problem: Problem, thinking: bool) -> dict[str, Any]:
    text = final_text(output, thinking)
    ans = extract_answer(text) if text is not None else None
    task = get_task(problem.metadata["task"])
    return {
        "correct": task.score_text(ans, problem) if ans is not None else 0.0,
        "has_answer": ans is not None,
        "closed_thinking": text is not None,
        "extracted": ans,
    }


def bootstrap_ci(per_problem: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean over problems (problems resampled with replacement)."""
    if len(per_problem) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_problem), size=(n_boot, len(per_problem)))
    means = per_problem[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def summarize(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-completion records into one row per (task, level)."""
    groups: dict[tuple[str, int], dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        groups[(r["task"], r["level"])][r["problem_index"]].append(r)

    rows = []
    for (task, level), probs in sorted(groups.items()):
        per_problem, pk, fmt, closed, length, trunc = [], [], [], [], [], []
        for comps in probs.values():
            c = [x["correct"] for x in comps]
            per_problem.append(np.mean(c))
            pk.append(pass_at_k(len(c), int(sum(v == 1.0 for v in c)), len(c)))
            fmt += [x["has_answer"] for x in comps]
            closed += [x["closed_thinking"] for x in comps]
            length += [x["num_tokens"] for x in comps]
            trunc += [x["finish_reason"] == "length" for x in comps]
        pp = np.array(per_problem)
        lo, hi = bootstrap_ci(pp)
        k = len(next(iter(probs.values())))
        comps_all = [x for comps in probs.values() for x in comps]
        tool = {}
        if "tool_calls" in comps_all[0]:  # tool condition
            tool = {
                "tool_calls": float(np.mean([x["tool_calls"] for x in comps_all])),
                "called": float(np.mean([x["tool_calls"] > 0 for x in comps_all])),
                "tool_errors": float(np.mean([x.get("tool_errors", 0) for x in comps_all])),
                "model_tokens": float(np.mean([x.get("model_tokens", x["num_tokens"]) for x in comps_all])),
            }
        rows.append({
            "task": task, "level": level, "problems": len(pp), "samples": k,
            "pass@1": float(pp.mean()), "ci_low": lo, "ci_high": hi,
            f"pass@{k}": float(np.mean(pk)),
            "format_ok": float(np.mean(fmt)), "thinking_closed": float(np.mean(closed)),
            "truncated": float(np.mean(trunc)), "mean_tokens": float(np.mean(length)), **tool,
        })
    return rows


def to_markdown(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(no results)"
    k = rows[0]["samples"]
    tool = "tool_calls" in rows[0]
    head = (f"| task | lvl | pass@1 [95% CI] | pass@{k} | format | truncated | tokens |"
            + (" calls | called | model tokens |" if tool else "") + "\n"
            "|---|---:|---|---:|---:|---:|---:|" + ("---:|---:|---:|" if tool else ""))
    lines = [head]
    for r in rows:
        line = (
            f"| {r['task']} | {r['level']} | {r['pass@1']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] "
            f"| {r[f'pass@{k}']:.2f} | {r['format_ok']:.2f} | {r['truncated']:.2f} | {r['mean_tokens']:.0f} |"
        )
        if tool:
            line += f" {r['tool_calls']:.2f} | {r['called']:.2f} | {r['model_tokens']:.0f} |"
        lines.append(line)
    return "\n".join(lines)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
