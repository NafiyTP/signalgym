# Tool-use condition: design

Goal: let the model run Python (numpy / scipy) while it reasons, train it with the same
verifier reward, and measure (1) whether the cells that are intractable by hand
(IIR order >= 3, 16- to 64-point DFTs, AR(>= 2)) become solvable, (2) whether the model
learns to call the tool only when useful (calls per cell), (3) OOD generalisation with
vs without the tool.

## 1. Interaction format

One assistant turn, interleaved with environment text. The model writes

```
... reasoning ...
<python>
import numpy as np
print(np.abs(np.roots([1, -0.5, 0.2, -0.1])).max())
</python>
```

Generation stops on the string `</python>`. The environment runs the code and appends

```

<output>
0.5
</output>
```

to the same assistant turn, then generation resumes. The episode ends when the model emits
its end-of-turn token (normally right after `<answer>...</answer>`) or when the token
budget is exhausted.

* **Max 4 executed calls** per episode. A 5th `<python>` block is not executed: the
  environment answers `<output>Tool call limit reached (4): no more code will be executed.
  Give your final answer.</output>`. This message counts as a (non-executed) call in the
  logs (`tool_calls_refused`).
* **Stateless calls**: each block runs in a fresh process. Variables do not persist. This is
  stated in the system prompt; it avoids hidden state and makes every call reproducible.
* **Notebook echo**: a final bare expression is printed (`np.roots(c)` alone shows the roots),
  because small models often forget `print`.
* **Empty output** is reported as `(no output: use print() to show results)`.
* **Tag hygiene**: inside the returned output, the strings `<answer`, `</answer`, `<output`,
  `</output`, `<python`, `</python` are defanged (`<` replaced by `&lt;`), so the tool can
  never produce an answer block or close the output block early.

Implemented in `src/signalgym/multiturn.py` (backend-agnostic loop) and
`src/signalgym/tools.py` (sandbox).

### Why not TRL's native `tools=` argument

TRL 1.17.1 (`trl/trainer/grpo_trainer.py`, checked in the installed source) offers three
mechanisms:

1. `GRPOTrainer(tools=[fn, ...])` + `GRPOConfig.max_tool_calling_iterations`: tool calls are
   parsed by the chat template's **JSON function-calling** format (Qwen3:
   `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`), results are added as a
   `tool` message, and `_tool_call_loop` builds a `tool_mask` (0 on tool-result tokens).
   Requires transformers >= 5 and a template with a `response_schema`.
2. `environment_factory=`: same mechanism, methods of an environment object become tools,
   and `get_reward()` can supply the reward. Requires transformers >= 5.2.
3. `rollout_func(prompts, trainer) -> {"prompt_ids", "completion_ids", "logprobs", ...}`
   (experimental): a custom generation loop. An extra `"env_mask"` field is used as the
   tool mask (0 = environment tokens, excluded from the loss and from the vLLM
   importance-sampling correction). All other returned fields are forwarded to the reward
   functions as keyword arguments.

We use **(3)**. Reasons: the required format is `<python>...</python>` code blocks, not
JSON arguments (code inside a JSON string means escaping every quote and newline, which a
1.7B model gets wrong often and which would confound "cannot compute" with "cannot escape
JSON"); the tool output is appended inside the assistant turn, so no chat-template
re-rendering happens between calls (no tokenisation drift: we only concatenate token ids);
and the same loop runs at evaluation time in `scripts/eval_zeroshot.py --tool` with plain
vLLM, so training and evaluation see exactly the same environment.

### Plugging into GRPOTrainer (TRL 1.17)

`scripts/train_grpo_tool.py`:

* `GRPOTrainer(..., rollout_func=rollout_func)` with `use_vllm=True, vllm_mode="colocate"`
  (single 3090, as for the baseline). Server mode is not supported by our rollout: it
  needs direct access to `trainer.vllm_generation.llm` (an in-process `vllm.LLM`).
  Before calling `rollout_func`, TRL syncs the LoRA-merged weights into vLLM when the
  step changed, so the rollout always samples from the current policy.
* `rollout_func` receives the per-process prompt list, which already contains each prompt
  `num_generations` times (TRL's `RepeatSampler`); we generate one trajectory per entry.
  It tokenises each prompt with the chat template (`enable_thinking=False`), runs the
  multi-turn loop with batched `llm.generate` calls (one call per "round": all active
  trajectories advance together until they stop at `</python>` or end), and returns
  * `prompt_ids`, `completion_ids` (model tokens and tool tokens concatenated),
  * `logprobs` (sampled-token logprob from vLLM, `logprobs=0`, `processed_logprobs` mode as
    set by TRL; 0.0 on tool tokens),
  * `env_mask` (1 = model token, 0 = tool token),
  * per-completion extra fields: `tool_calls`, `tool_errors`, `tool_timeouts`,
    `tool_calls_refused`, `model_tokens`, `stop_reason`.
* Sampling: same as the baseline (temperature 0.8, top_p 1.0) so TRL's importance-sampling
  correction stays exact.
* Budget: `max_completion_length = 3072` tokens **in total** (model + tool tokens); each
  generation call gets `max_tokens = budget - tokens so far`; a tool output that does not
  fit is cut and the episode ends as truncated. `vllm_max_model_length = 4096` covers the
  prompt (< 700 tokens with the system prompt) plus the budget. Model tokens are logged
  separately so the comparison with the 2048-token no-tool baseline can be made on model
  tokens. (Decision: 3072 rather than 2048 because 4 outputs of up to 1 kB can take about
  1000 tokens; a model that calls the tool should not be penalised in reasoning budget.)
* Tool execution: all code blocks of a round run in parallel in the sandbox pool
  (`SIGNALGYM_TOOL_WORKERS`, default min(8, CPUs); the 3090 jobs have 4 CPUs).

## 2. Sandbox (`signalgym.tools.run_python`)

| requirement | implementation |
|---|---|
| subprocess | a pool of "zygote" processes (`python -I`, self-contained script that never imports signalgym), each pre-imports numpy/scipy and **forks one child per call**; fallback: one cold interpreter per call |
| numpy / scipy only | import allowlist on imports issued by the model's code: numpy, scipy, math, cmath, fractions, decimal, statistics, itertools, functools, collections, operator, random, re, string, heapq, bisect, copy, dataclasses, typing, numbers. `np`, `numpy`, `scipy`, `math`, `cmath` are predefined |
| timeout 5 s | `ITIMER_REAL` alarm in the child (clean `TimeoutError` message), `RLIMIT_CPU`, and a parent-side wall-clock kill of the whole process group at 5 + 2 s |
| no network | audit hook blocks `socket.*` events (+ `socket`, `urllib`, `http` are not importable) |
| no file writes | audit hook rejects any `open` in a write mode, `os.remove/rename/mkdir/...`; `RLIMIT_FSIZE = 0`; cwd is an empty temp dir deleted after the call |
| no reading the solution | the child holds no problem data (answer lives only in the trainer process); signalgym is not importable (allowlist) and file reads outside the Python installation are blocked (so `src/signalgym/*.py` cannot be read either); directory listing blocked; environment reduced to `PATH`/locale + thread vars (no `HF_TOKEN`) |
| output truncated to 1 kB | stdout+stderr merged, the parent reads at most 1025 bytes and drains the rest; `... [output truncated]` appended |
| errors returned cleanly | traceback filtered to frames of the model's code (`File "<python>", line N`), e.g. `ZeroDivisionError: division by zero` |
| other | `RLIMIT_AS` = 2 GB (a huge allocation raises `MemoryError`), no core dumps, process creation / `ctypes` / `os.system` / `os.kill` blocked by the audit hook, BLAS threads = 1 |

Threat model: this guards against a policy that stumbles on or is optimised toward escape
hatches, not against a determined human attacker (CPython-level sandboxes are escapable in
principle). Defence in depth comes from the job itself running as an unprivileged user on
a compute node. Not done (needs privileges): network namespaces, seccomp, read-only mounts.

## 3. Reward

Same verifier (`signalgym.score` logic), applied to the **model-written text only**:
`<output>...</output>` and `<python>...</python>` blocks are removed before extracting the
last `<answer>` block. Consequences: the answer must be stated in prose by the model; an
answer printed by code (`print("<answer>0.5</answer>")`) or appearing in a tool output does
not count. Recomputing the answer by brute force inside the tool is legitimate and rewarded
(that is the point of the condition).

Binary reward, no bonus or penalty for tool calls (we want to see whether the model learns
when to call by itself; a call costs tokens of budget, which is already an implicit cost).

Logged at every step, per cell (`task_Llevel`): accuracy, mean tool calls, fraction of
completions with at least one call, tool error rate, timeouts, refused calls, mean model
tokens, truncation rate. Also logged as extra columns of the completions table.

## 4. System prompt

```
You can use a Python interpreter to help you. To run code, write it between <python> and
</python>; it is executed when you write </python>, and what it prints is shown to you
between <output> and </output>. numpy (as np) and scipy are available; no other packages,
no files, no internet, 5 seconds per run. Each run starts from scratch (variables are not
kept), and you can run code at most 4 times. Use print() to see results. When you are
done, write your final answer in plain text inside <answer></answer> tags, not inside code.
```

The problem text (with its `<answer>` format instruction) is the user message, unchanged.
Constant: `signalgym.multiturn.TOOL_SYSTEM_PROMPT`.

## 5. Risks and mitigations

| risk | mitigation / what to watch |
|---|---|
| reading the solution (files, environment, signalgym generators, problem metadata) | answer never sent to the child; signalgym not importable; reads outside the Python prefix blocked; minimal env; tested in `tests/test_tools.py` |
| regenerating the problem from the generator (search over seeds) | generator unreachable from the sandbox (see above) |
| answer smuggled through tool output | `<output>`/`<python>` blocks are stripped before scoring; tags defanged in outputs |
| fabricated output (model writes `<output>` itself) | stripped before scoring as well, harmless; we log how often model text contains `<output>` |
| hedging via code (printing many candidates) | irrelevant: only the prose `<answer>` counts and it must hold exactly one value |
| denial of service (infinite loops, fork bombs, huge allocations, huge prints) | 5 s alarm + process-group kill, RLIMIT_AS, fork blocked, output capped and drained |
| tool latency slows training | fork from warm zygote: about 10 ms per call (measured locally), runs in parallel during a round; worst case 4 rounds x 7 s if a block times out |
| tool overuse (calls on trivial cells) | not penalised, but logged per cell; a question of the study |
| reward hacking through the 4-call limit message or truncated outputs | the messages contain no task information |
| collapse to never calling the tool (no gradient on cells at 0) | base-model calibration with the tool first (`eval_zeroshot.py --tool`), then choose training cells where pass@1 is in [0.05, 0.8] with the tool |
| training / eval mismatch | the same `multiturn.rollout` is used in both |
| tokenization drift between turns | none: we concatenate token ids, nothing is re-rendered |
| truncated episodes | TRL's `mask_truncated_completions` stays off (as in the baseline); truncation rate per cell is logged |

## 6. Plan on the cluster

1. Smoke test: 5 steps, 200 problems (`docs/LOG.md` has the exact command).
2. Zero-shot calibration of the base model **with the tool** on all 30 cells (n = 30,
   4 samples), to pick the training cells.
3. 2 seeds x 400 steps with the tool.
4. Evaluation of every 100-step checkpoint on all 30 cells, with the tool, paired with the
   base model with the tool (and with the no-tool runs for the cross comparison).
