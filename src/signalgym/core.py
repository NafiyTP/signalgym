"""Core abstractions: Problem, Task, registry and dataset creation."""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from .answers import extract_answer

ANSWER_INSTRUCTION = (
    "\n\nGive your final answer inside <answer></answer> tags, formatted as: {fmt}"
)


@dataclass
class Problem:
    question: str
    answer: str  # canonical reference answer (string, as a model should write it)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Reasoning-Gym compatible entry."""
        return {"question": self.question, "answer": self.answer, "metadata": self.metadata}


class Task(ABC):
    """A family of procedurally generated, automatically verifiable problems.

    Subclasses implement `_generate` (returns question body, canonical answer,
    answer format hint, extra metadata) and `score_text` (scores the extracted
    answer text in [0, 1]).
    """

    name: str = ""
    description: str = ""
    num_levels: int = 5

    def generate(self, rng: np.random.Generator, level: int) -> Problem:
        if not 0 <= level < self.num_levels:
            raise ValueError(f"{self.name}: level must be in [0, {self.num_levels - 1}]")
        body, answer, fmt, meta = self._generate(rng, level)
        question = body + ANSWER_INSTRUCTION.format(fmt=fmt)
        meta = {"task": self.name, "level": level, **meta}
        return Problem(question=question, answer=answer, metadata=meta)

    @abstractmethod
    def _generate(
        self, rng: np.random.Generator, level: int
    ) -> tuple[str, str, str, dict[str, Any]]: ...

    @abstractmethod
    def score_text(self, answer_text: Optional[str], problem: Problem) -> float:
        """Score an already-extracted answer string (no tags)."""

    def score(self, response: Optional[str], problem: Problem) -> float:
        """Score a full model response (reads the last <answer> block)."""
        return self.score_text(extract_answer(response), problem)


TASKS: dict[str, Task] = {}


def register(cls: type[Task]) -> type[Task]:
    inst = cls()
    if not inst.name or inst.name in TASKS:
        raise ValueError(f"invalid or duplicate task name: {inst.name!r}")
    TASKS[inst.name] = inst
    return cls


def get_task(name: str) -> Task:
    try:
        return TASKS[name]
    except KeyError as e:
        raise KeyError(f"unknown task {name!r}; available: {sorted(TASKS)}") from e


def item_rng(task_name: str, seed: int, index: int, level: int = -1) -> np.random.Generator:
    """Independent, reproducible RNG per (task, seed, index[, level])."""
    return np.random.default_rng([zlib.crc32(task_name.encode()), seed, index, level + 1])


def create_dataset(
    name: str,
    size: int,
    seed: int = 0,
    level: Optional[int] = None,
    levels: Optional[Sequence[int]] = None,
) -> list[Problem]:
    """Generate `size` problems. Either a fixed `level`, or a uniform mix over `levels`."""
    task = get_task(name)
    if level is not None and levels is not None:
        raise ValueError("pass either level or levels")
    pool = [level] if level is not None else list(levels or range(task.num_levels))
    out = []
    for i in range(size):
        pick = item_rng(name, seed, i)
        lvl = int(pool[int(pick.integers(len(pool)))]) if len(pool) > 1 else int(pool[0])
        p = task.generate(item_rng(name, seed, i, lvl), lvl)
        p.metadata.update(seed=seed, index=i)
        out.append(p)
    return out
