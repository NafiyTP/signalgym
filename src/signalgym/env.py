"""OpenEnv-style interface: `reset()` / `step(action)` around SignalGym problems.

Mirrors the OpenEnv `Environment` API (https://github.com/meta-pytorch/OpenEnv):
`reset()` returns an observation, `step(action)` returns an observation carrying
`reward` and `done`, `state` describes the episode. It has no dependency on the
`openenv` package; the dataclasses can be wrapped into OpenEnv's types directly.

Two modes:

* single turn (`tool=False`): the action is the full model response; it is scored with
  the task verifier and the episode ends.
* with the Python tool (`tool=True`): an action is one model segment. A segment that ends
  with `</python>` is executed in the sandbox and the observation is the
  `<output>...</output>` text to append (episode continues); any other segment is the end
  of the answer: the whole transcript is scored (prose only, as in training) and the
  episode ends. At most `max_tool_calls` blocks are executed.

    env = SignalGymEnv(cells="iir_spectral_radius:4", tool=True, seed=0)
    obs = env.reset()                       # obs.messages: system prompt + question
    obs = env.step(Action("<python>print(np.roots([1, -0.5, 0.06]))</python>"))
    obs = env.step(Action("The radius is <answer>0.300</answer>"))
    obs.reward, obs.done                    # 0.0 or 1.0, True
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import numpy as np

from .core import Problem, get_task, item_rng
from .evaluation import score_output
from .multiturn import (LIMIT_MESSAGE, MAX_REFUSED, MAX_TOOL_CALLS, TOOL_CLOSE, TOOL_SYSTEM_PROMPT, UNMATCHED_MESSAGE,
                        extract_code, format_observation, score_tool_output)
from .tools import ToolResult, run_python
from .training import EVAL_GUARD_N, EVAL_SEED, parse_cells


@dataclass
class Action:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Observation:
    text: str  # reset: the question; tool step: the <output> block to append; final step: ""
    done: bool = False
    reward: Optional[float] = None
    messages: list[dict[str, str]] = field(default_factory=list)  # chat prompt (reset only)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class State:
    episode_id: Optional[str] = None
    step_count: int = 0
    task: Optional[str] = None
    level: Optional[int] = None
    problem_index: Optional[int] = None
    tool_calls: int = 0
    tool_calls_refused: int = 0
    transcript: str = ""  # model segments and tool outputs, in order
    done: bool = False


class SignalGymEnv:
    """Procedural SignalGym environment with an OpenEnv-style API.

    Problems are drawn uniformly over `cells` ("task:levels,..." as in `signalgym.training`)
    with a reproducible RNG. Unless `seed == EVAL_SEED`, problems that belong to the first
    `EVAL_GUARD_N` evaluation problems of their cell are skipped (same guard as training).
    """

    def __init__(self, cells: Union[str, list[tuple[str, int]]] = "aliasing:0-4", seed: int = 0,
                 tool: bool = False, max_tool_calls: int = MAX_TOOL_CALLS,
                 execute: Optional[Callable[[str], ToolResult]] = None,
                 system_prompt: str = TOOL_SYSTEM_PROMPT):
        self.cells = parse_cells(cells) if isinstance(cells, str) else list(cells)
        if not self.cells:
            raise ValueError("no cells")
        self.seed = seed
        self.tool = tool
        self.max_tool_calls = max_tool_calls
        self.execute = execute or run_python
        self.system_prompt = system_prompt
        self._rng = np.random.default_rng([seed, 7])
        self._next_index: dict[tuple[str, int], int] = {}
        self._banned: dict[tuple[str, int], set[str]] = {}
        self.problem: Optional[Problem] = None
        self._state = State()

    # ------------------------------------------------------------------ OpenEnv API
    def reset(self, task: Optional[str] = None, level: Optional[int] = None) -> Observation:
        """Start an episode on a new problem (optionally from a given task / level)."""
        candidates = [c for c in self.cells if (task is None or c[0] == task) and (level is None or c[1] == level)]
        if not candidates:
            if task is None or level is None:
                raise ValueError(f"no configured cell matches task={task!r} level={level!r}")
            candidates = [(task, level)]
        cell = candidates[int(self._rng.integers(len(candidates)))]
        self.problem, index = self._draw(cell)
        self._state = State(episode_id=uuid.uuid4().hex, task=cell[0], level=cell[1], problem_index=index)
        messages = [{"role": "user", "content": self.problem.question}]
        if self.tool:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        return Observation(text=self.problem.question, messages=messages,
                           metadata={"task": cell[0], "level": cell[1], "tool": self.tool})

    def step(self, action: Union[Action, str]) -> Observation:
        if self.problem is None:
            raise RuntimeError("call reset() first")
        if self._state.done:
            raise RuntimeError("episode is over: call reset()")
        text = action.text if isinstance(action, Action) else action
        st = self._state
        st.step_count += 1
        st.transcript += text

        wants_tool = self.tool and text.rstrip().endswith(TOOL_CLOSE)
        too_long = st.tool_calls_refused >= MAX_REFUSED  # bound on refused calls (as in multiturn.rollout)
        if wants_tool and not too_long:
            code = extract_code(text)
            meta: dict[str, Any] = {"executed": False}
            if code is None:
                obs = format_observation(message=UNMATCHED_MESSAGE)
            elif st.tool_calls >= self.max_tool_calls:
                st.tool_calls_refused += 1
                obs = format_observation(message=LIMIT_MESSAGE)
            else:
                st.tool_calls += 1
                res = self.execute(code)
                obs = format_observation(res)
                meta = {"executed": True, "error": res.error, "timed_out": res.timed_out,
                        "truncated": res.truncated}
            st.transcript += obs
            return Observation(text=obs, done=False, reward=None, metadata=meta)

        scored = (score_tool_output(st.transcript, self.problem) if self.tool
                  else score_output(st.transcript, self.problem, thinking=False))
        st.done = True
        return Observation(text="", done=True, reward=float(scored["correct"]),
                           metadata={"extracted": scored["extracted"], "has_answer": scored["has_answer"],
                                     "answer": self.problem.answer, "tool_calls": st.tool_calls})

    @property
    def state(self) -> State:
        return self._state

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------ internals
    def _draw(self, cell: tuple[str, int]) -> tuple[Problem, int]:
        task_name, level = cell
        task = get_task(task_name)
        if self.seed != EVAL_SEED and cell not in self._banned:
            self._banned[cell] = {
                task.generate(item_rng(task_name, EVAL_SEED, i, level), level).question
                for i in range(EVAL_GUARD_N)
            }
        banned = self._banned.get(cell, set())
        k = self._next_index.get(cell, 0)
        for _ in range(10_000):
            p = task.generate(item_rng(task_name, self.seed, k, level), level)
            k += 1
            if p.question not in banned:
                break
        else:  # pragma: no cover  (tiny problem spaces only)
            raise RuntimeError(f"{task_name} L{level}: no problem outside the eval set")
        self._next_index[cell] = k
        p.metadata.update(seed=self.seed, index=k - 1)
        return p, k - 1
