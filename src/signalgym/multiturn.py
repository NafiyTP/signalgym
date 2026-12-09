"""Multi-turn rollouts with a Python tool (tool-use condition, see docs/tool_use.md).

The model writes `<python>...</python>`; generation stops on `</python>`, the code runs in
the sandbox and `<output>...</output>` is appended to the same assistant turn, then
generation resumes. Everything is done on token ids (no re-rendering of the chat
template between calls), so the ids the trainer sees are exactly the ids that were
sampled, plus environment tokens marked 0 in `env_mask`.

The loop is backend-agnostic: it takes a `generate` callable (batched) and a tokenizer.
`make_vllm_generate` adapts a `vllm.LLM`; `ScriptedGenerator` + `CharTokenizer` are a
fake model for tests and pipeline checks without a GPU.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence

from .answers import extract_answer
from .core import Problem, get_task
from .tools import ToolResult, run_python

MAX_TOOL_CALLS = 4
MAX_REFUSED = 2  # code blocks answered with the limit message before the episode is stopped
TOOL_OPEN, TOOL_CLOSE = "<python>", "</python>"
OUT_OPEN, OUT_CLOSE = "<output>", "</output>"

TOOL_SYSTEM_PROMPT = (
    "You can use a Python interpreter to help you. To run code, write it between <python> and "
    "</python>; it is executed when you write </python>, and what it prints is shown to you between "
    "<output> and </output>. numpy (as np) and scipy are available; no other packages, no files, no "
    "internet, 5 seconds per run. Each run starts from scratch (variables are not kept), and you can run "
    f"code at most {MAX_TOOL_CALLS} times. Use print() to see results. When you are done, write your final "
    "answer in plain text inside <answer></answer> tags, not inside code."
)
EMPTY_OUTPUT = "(no output: use print() to show results)"
LIMIT_MESSAGE = (f"Tool call limit reached ({MAX_TOOL_CALLS}): no more code will be executed. "
                 "Give your final answer.")
UNMATCHED_MESSAGE = "Error: closing python tag without an opening python tag: nothing was executed."

_TAG_RE = re.compile(r"<(/?)(answer|output|python)\b", re.I)
_BLOCK_RE = re.compile(r"<python>.*?(?:</python>|$)|<output>.*?(?:</output>|$)", re.S | re.I)
_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*\n|\n?\s*```\s*$")


# --------------------------------------------------------------------------- text helpers

def tool_prompt(question: str, system_prompt: str = TOOL_SYSTEM_PROMPT) -> list[dict[str, str]]:
    """Chat messages for the tool condition: the system prompt + the unchanged problem text."""
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]


def defang(text: str) -> str:
    """Neutralise answer/output/python tags inside tool output (`<answer>` -> `&lt;answer>`)."""
    return _TAG_RE.sub(lambda m: "&lt;" + m.group(1) + m.group(2), text)


def format_observation(result: Optional[ToolResult] = None, message: Optional[str] = None) -> str:
    """Text appended after a code block. Tool output is defanged; environment messages are trusted."""
    if message is not None:
        body = message
    else:
        out = result.output if result is not None else ""
        body = defang(out) if out.strip() else EMPTY_OUTPUT
    return f"\n{OUT_OPEN}\n{body}\n{OUT_CLOSE}\n"


def extract_code(segment: str) -> Optional[str]:
    """Code of the block closed at the end of `segment` (None if there is no opening tag)."""
    end = segment.rfind(TOOL_CLOSE)
    if end < 0:
        return None
    start = segment.rfind(TOOL_OPEN, 0, end)
    if start < 0:
        return None
    code = segment[start + len(TOOL_OPEN): end]
    return _FENCE_RE.sub("", code).strip("\n")


def strip_tool_blocks(text: str) -> str:
    """Model-written text only: drop <python> code and <output> blocks before scoring."""
    return _BLOCK_RE.sub(" ", text)


def score_tool_output(text: str, problem: Problem) -> dict[str, Any]:
    """Same verifier as the no-tool condition, applied to the prose outside code / output blocks."""
    ans = extract_answer(strip_tool_blocks(text))
    task = get_task(problem.metadata["task"])
    return {
        "correct": task.score_text(ans, problem) if ans is not None else 0.0,
        "has_answer": ans is not None,
        "closed_thinking": True,
        "extracted": ans,
    }


# --------------------------------------------------------------------------- backend interface

@dataclass
class GenOutput:
    token_ids: list[int]
    text: str
    logprobs: Optional[list[float]] = None  # logprob of each sampled token
    finish_reason: str = "stop"  # "stop" (end of turn or stop string) or "length"


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


# generate(prompts as token ids, max new tokens per prompt) -> one GenOutput per prompt.
# Must stop on "</python>" (and include it in the output) and on end of turn.
GenerateFn = Callable[[list[list[int]], list[int]], list[GenOutput]]
ExecuteFn = Callable[[str], ToolResult]


@dataclass
class Trajectory:
    prompt_ids: list[int]
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    env_mask: list[int] = field(default_factory=list)  # 1 = sampled by the model, 0 = environment
    text: str = ""  # decoded completion, model and tool text interleaved
    tool_calls: int = 0  # executed calls
    tool_errors: int = 0
    tool_timeouts: int = 0
    tool_calls_refused: int = 0  # blocks written after the limit (not executed)
    finish_reason: str = ""  # "stop", "length" (budget exhausted), "tool_limit" (too many refused blocks)
    done: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)  # code + output of every call

    @property
    def model_tokens(self) -> int:
        return int(sum(self.env_mask))

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    def stats(self) -> dict[str, Any]:
        return {"tool_calls": self.tool_calls, "tool_errors": self.tool_errors,
                "tool_timeouts": self.tool_timeouts, "tool_calls_refused": self.tool_calls_refused,
                "tool_observations": len(self.calls), "model_tokens": self.model_tokens,
                "total_tokens": len(self.completion_ids),
                "finish_reason": self.finish_reason}


def rollout(prompt_ids: list[list[int]], generate: GenerateFn, tokenizer: Tokenizer,
            max_completion_tokens: int, max_calls: int = MAX_TOOL_CALLS,
            execute: Optional[ExecuteFn] = None, workers: int = 8,
            max_refused: int = MAX_REFUSED) -> list[Trajectory]:
    """Run one tool-augmented episode per prompt, batching generation across episodes.

    Each round: generate for every active episode, then run the code of the episodes that
    stopped on `</python>` (in parallel), append the observations, repeat. The completion
    (model + tool tokens) never exceeds `max_completion_tokens`. An episode that keeps
    writing code blocks after the limit is stopped after `max_refused` refusals (bounds the
    number of generation rounds).
    """
    execute = execute or run_python
    trajs = [Trajectory(prompt_ids=list(p)) for p in prompt_ids]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        while True:
            active = [t for t in trajs if not t.done]
            if not active:
                break
            budgets = [max_completion_tokens - len(t.completion_ids) for t in active]
            outs = generate([t.prompt_ids + t.completion_ids for t in active], budgets)
            pending: list[tuple[Trajectory, str]] = []
            for t, out, budget in zip(active, outs, budgets):
                ids = list(out.token_ids)[:budget]
                t.completion_ids += ids
                t.logprobs += list(out.logprobs)[: len(ids)] if out.logprobs is not None else [0.0] * len(ids)
                t.env_mask += [1] * len(ids)
                t.text += out.text
                if out.finish_reason == "length" or len(t.completion_ids) >= max_completion_tokens:
                    t.done, t.finish_reason = True, "length"
                elif out.text.rstrip().endswith(TOOL_CLOSE):
                    pending.append((t, out.text))
                else:
                    t.done, t.finish_reason = True, "stop"

            jobs = []
            for t, segment in pending:
                code = extract_code(segment)
                if code is None:
                    t.tool_errors += 1
                    jobs.append((t, None, None, UNMATCHED_MESSAGE))
                elif t.tool_calls >= max_calls:
                    t.tool_calls_refused += 1
                    if t.tool_calls_refused > max_refused:
                        t.done, t.finish_reason = True, "tool_limit"
                        continue
                    jobs.append((t, code, None, LIMIT_MESSAGE))
                else:
                    t.tool_calls += 1
                    jobs.append((t, code, pool.submit(execute, code), None))
            for t, code, fut, message in jobs:
                result = fut.result() if fut is not None else None
                if result is not None:
                    t.tool_errors += int(result.error)
                    t.tool_timeouts += int(result.timed_out)
                obs = format_observation(result, message)
                t.calls.append({"code": code, "output": obs, "executed": result is not None})
                obs_ids = tokenizer.encode(obs)
                room = max_completion_tokens - len(t.completion_ids)
                if len(obs_ids) >= room:  # the observation does not fit: cut it and stop the episode
                    obs_ids = obs_ids[:room]
                    t.done, t.finish_reason = True, "length"
                    obs = tokenizer.decode(obs_ids)
                t.completion_ids += obs_ids
                t.logprobs += [0.0] * len(obs_ids)
                t.env_mask += [0] * len(obs_ids)
                t.text += obs
    return trajs


# --------------------------------------------------------------------------- backends

def make_vllm_generate(llm: Any, temperature: float, top_p: float = 1.0, top_k: int = 0,
                       seed: Optional[int] = None, lora_request: Any = None,
                       min_p: float = 0.0) -> GenerateFn:
    """Batched generation with a `vllm.LLM`, stopping on `</python>` (kept in the output).

    top_k = 0 disables top-k (vLLM >= 0.22, the range TRL 1.17 requires)."""
    from vllm import SamplingParams

    def generate(prompts: list[list[int]], max_tokens: list[int]) -> list[GenOutput]:
        params = [SamplingParams(n=1, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                                 max_tokens=max(1, m), stop=[TOOL_CLOSE], include_stop_str_in_output=True,
                                 logprobs=0, seed=None if seed is None else seed + i)
                  for i, m in enumerate(max_tokens)]
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sampling_params=params, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            lps = None
            if c.logprobs is not None:  # logprob of the sampled token (TRL keeps the same value)
                lps = []
                for tok, step in zip(c.token_ids, c.logprobs):
                    if not step or tok not in step:
                        raise RuntimeError("vLLM did not return the sampled token's logprob")
                    lps.append(float(step[tok].logprob))  # NaN stays NaN: TRL neutralises it
            res.append(GenOutput(token_ids=list(c.token_ids), text=c.text, logprobs=lps,
                                 finish_reason="length" if c.finish_reason == "length" else "stop"))
        return res

    return generate


class CharTokenizer:
    """One token per character (code point). Test double for `Tokenizer`."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(chr(i) for i in ids)


class ScriptedGenerator:
    """Fake model: episode i emits scripts[i][0], then scripts[i][1] after the first tool call, ...

    Episodes are recognised by their prompt (the prompt must be the prefix of the context).
    Mimics vLLM: stops right after `</python>`, truncates to `max_tokens` (finish "length").
    """

    def __init__(self, tokenizer: Tokenizer, scripts: dict[str, list[str]]):
        self.tok = tokenizer
        self.scripts = scripts
        self.calls = 0

    def __call__(self, prompts: list[list[int]], max_tokens: list[int]) -> list[GenOutput]:
        self.calls += 1
        res = []
        for ids, m in zip(prompts, max_tokens):
            ctx = self.tok.decode(ids)
            key = next(k for k in self.scripts if ctx.startswith(k))
            turn = ctx[len(key):].count(OUT_CLOSE)  # observations appended after the prompt
            segs = self.scripts[key]
            seg = segs[turn] if turn < len(segs) else "<answer>none</answer>"
            if TOOL_CLOSE in seg:
                seg = seg[: seg.index(TOOL_CLOSE) + len(TOOL_CLOSE)]
            out = self.tok.encode(seg)
            finish = "stop"
            if len(out) > m:
                out, finish = out[:m], "length"
            res.append(GenOutput(token_ids=out, text=self.tok.decode(out), logprobs=[-0.5] * len(out),
                                 finish_reason=finish))
        return res


# --------------------------------------------------------------------------- TRL integration

class HFTokenizer:
    """Adapter from a Hugging Face tokenizer to the `Tokenizer` protocol (no special tokens added)."""

    def __init__(self, tokenizer: Any):
        self.tok = tokenizer

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def encode_chat(self, messages: list[dict[str, str]], **chat_template_kwargs: Any) -> list[int]:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            **chat_template_kwargs)
        return self.encode(text)


def make_trl_rollout_func(tokenizer: Any, get_generate: Callable[[Any], GenerateFn],
                          max_completion_tokens: int, max_calls: int = MAX_TOOL_CALLS,
                          chat_template_kwargs: Optional[dict[str, Any]] = None,
                          execute: Optional[ExecuteFn] = None, workers: int = 8) -> Callable[..., dict[str, Any]]:
    """`rollout_func` for TRL's GRPOTrainer (1.17, experimental API).

    TRL calls it with the per-process prompt list (each prompt already repeated
    `num_generations` times by its sampler) and the trainer; we return one tool episode per
    entry. `env_mask` marks tool tokens (0), excluded from the loss and from the
    importance-sampling correction; the other fields reach the reward functions as kwargs.
    `get_generate(trainer)` returns the batched generate function (e.g. built on
    `trainer.vllm_generation.llm`).
    """
    tok = tokenizer if isinstance(tokenizer, HFTokenizer) else HFTokenizer(tokenizer)
    kwargs = chat_template_kwargs if chat_template_kwargs is not None else {"enable_thinking": False}

    def rollout_func(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        prompt_ids = [tok.encode_chat(p, **kwargs) if isinstance(p, list) else tok.encode(p) for p in prompts]
        trajs = rollout(prompt_ids, get_generate(trainer), tok, max_completion_tokens, max_calls=max_calls,
                        execute=execute, workers=workers)
        out: dict[str, Any] = {
            "prompt_ids": [t.prompt_ids for t in trajs],
            "completion_ids": [t.completion_ids for t in trajs],
            "logprobs": [t.logprobs for t in trajs],
            "env_mask": [t.env_mask for t in trajs],
        }
        for key in ("tool_calls", "tool_errors", "tool_timeouts", "tool_calls_refused", "tool_observations",
                    "model_tokens"):
            out[key] = [t.stats()[key] for t in trajs]
        return out

    return rollout_func
