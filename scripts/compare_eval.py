"""Paired comparison of two evaluations (e.g. base model vs a GRPO checkpoint).

Both evaluations use the same eval seed, so problem i of a cell is the same problem
in both: we compare per problem (paired bootstrap), restricted to the problems both
evaluations contain. Cells used for training are marked "train", the others "OOD".

    python scripts/compare_eval.py outputs/eval/Qwen3-1.7B-nothink-2048 \
        outputs/eval/c-seed1-checkpoint-200-nothink-2048
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from signalgym.training import DEFAULT_TRAIN_CELLS, parse_cells


def load(d: Path) -> dict[tuple[str, int], dict[int, float]]:
    """(task, level) -> {problem_index: mean correctness over samples}."""
    acc: dict[tuple[str, int], dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for f in d.glob("chunk_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            acc[(r["task"], r["level"])][r["problem_index"]].append(r["correct"])
    return {cell: {i: float(np.mean(v)) for i, v in probs.items()} for cell, probs in acc.items()}


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    deltas = (b[idx] - a[idx]).mean(axis=1)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--train-cells", default=DEFAULT_TRAIN_CELLS)
    args = ap.parse_args()

    base, new = load(args.base), load(args.new)
    train = set(parse_cells(args.train_cells))
    print(f"base: {args.base.name}\nnew:  {args.new.name}\n")
    print(f"{'task':20s} {'lvl':>3s} {'set':>5s} {'n':>3s} {'base':>6s} {'new':>6s} {'delta [95% CI]':>22s}")
    groups: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for cell in sorted(set(base) & set(new)):
        common = sorted(set(base[cell]) & set(new[cell]))
        a = np.array([base[cell][i] for i in common])
        b = np.array([new[cell][i] for i in common])
        lo, hi = paired_ci(a, b)
        tag = "train" if cell in train else "OOD"
        groups[tag].append((a, b))
        sig = "*" if lo > 0 or hi < 0 else " "
        print(f"{cell[0]:20s} {cell[1]:3d} {tag:>5s} {len(common):3d} {a.mean():6.2f} {b.mean():6.2f} "
              f"{b.mean() - a.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]{sig}")
    print("\n* = 95% CI excludes 0")
    for tag in ("train", "OOD"):
        if groups[tag]:
            a = np.concatenate([g[0] for g in groups[tag]])
            b = np.concatenate([g[1] for g in groups[tag]])
            lo, hi = paired_ci(a, b)
            print(f"{tag:>5s} cells, all problems pooled: base {a.mean():.3f} -> new {b.mean():.3f} "
                  f"(delta {b.mean() - a.mean():+.3f} [{lo:+.3f}, {hi:+.3f}])")


if __name__ == "__main__":
    main()
