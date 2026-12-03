"""SignalGym: procedural, verifiable signal-processing reasoning tasks for RLVR."""

from . import tasks  # noqa: F401  (registers all tasks)
from .answers import extract_answer
from .core import TASKS, Problem, Task, create_dataset, get_task

__all__ = ["TASKS", "Problem", "Task", "create_dataset", "get_task", "extract_answer", "score"]
__version__ = "0.5.0.dev0"


def score(response: str, problem: Problem) -> float:
    """Score a full model response against a problem (reads the last <answer> block)."""
    return get_task(problem.metadata["task"]).score(response, problem)
