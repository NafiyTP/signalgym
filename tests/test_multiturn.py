"""Multi-turn tool loop, driven by a scripted fake model (no GPU, no real model)."""

import signalgym as sg
from signalgym.multiturn import (EMPTY_OUTPUT, LIMIT_MESSAGE, MAX_REFUSED, MAX_TOOL_CALLS, UNMATCHED_MESSAGE, CharTokenizer,
                                 ScriptedGenerator, defang, extract_code, rollout, score_tool_output,
                                 strip_tool_blocks)
from signalgym.tools import ToolResult

TOK = CharTokenizer()


def fake_exec(code: str) -> ToolResult:
    """Deterministic stand-in for the sandbox: evaluates trivial expressions."""
    if "raise" in code:
        return ToolResult(output="ValueError: boom", error=True)
    if "sleep" in code:
        return ToolResult(output="TimeoutError: time limit exceeded", error=True, timed_out=True)
    if "print" not in code:
        return ToolResult(output="")
    return ToolResult(output=str(eval(code.strip()[len("print("):-1])))


def run(scripts, budget=10_000, execute=fake_exec, **kw):
    gen = ScriptedGenerator(TOK, scripts)
    trajs = rollout([TOK.encode(p) for p in scripts], gen, TOK, budget, execute=execute, **kw)
    return gen, trajs


def check_alignment(t):
    assert len(t.completion_ids) == len(t.logprobs) == len(t.env_mask)
    assert TOK.decode(t.completion_ids) == t.text


def test_parsing_helpers():
    assert extract_code("think <python>\nprint(1)\n</python>") == "print(1)"
    assert extract_code("<python>```python\nprint(2)\n```</python>") == "print(2)"
    assert extract_code("no open </python>") is None
    assert extract_code("<python>a</python> then <python>b</python>") == "b"
    assert defang("<answer>3</answer> </output>") == "&lt;answer>3&lt;/answer> &lt;/output>"
    s = "x <python>print('<answer>1</answer>')</python>\n<output>\n1\n</output>\n<answer>2</answer>"
    assert "<answer>1" not in strip_tool_blocks(s) and "<answer>2</answer>" in strip_tool_blocks(s)


def test_single_call_then_answer():
    gen, [t] = run({"P1:": ["Let me compute. <python>\nprint(6*7)\n</python>", " So <answer>42</answer>"]})
    assert gen.calls == 2  # two generation rounds
    assert t.tool_calls == 1 and t.tool_errors == 0 and t.finish_reason == "stop"
    assert "\n<output>\n42\n</output>\n" in t.text
    assert t.text.endswith("<answer>42</answer>")
    check_alignment(t)
    # env_mask is 0 exactly on the observation, logprobs 0.0 there
    obs = "\n<output>\n42\n</output>\n"
    start = t.text.index(obs)
    assert t.env_mask[start:start + len(obs)] == [0] * len(obs)
    assert set(t.logprobs[start:start + len(obs)]) == {0.0}
    assert t.model_tokens == len(t.text) - len(obs)
    assert all(m == 1 for m in t.env_mask[:start]) and all(m == 1 for m in t.env_mask[start + len(obs):])


def test_no_call_and_batching_of_mixed_episodes():
    gen, trajs = run({
        "A:": ["direct <answer>1</answer>"],
        "B:": ["<python>print(1+1)</python>", "<python>print(2+2)</python>", "<answer>4</answer>"],
    })
    a, b = trajs
    assert a.tool_calls == 0 and a.env_mask == [1] * len(a.completion_ids)
    assert b.tool_calls == 2 and b.text.endswith("<answer>4</answer>")
    assert gen.calls == 3  # A finishes in round 1, B needs 3 rounds
    for t in trajs:
        check_alignment(t)


def test_call_limit():
    segs = [f"<python>print({i})</python>" for i in range(MAX_TOOL_CALLS + 2)] + ["<answer>0</answer>"]
    _, [t] = run({"P:": segs})
    assert t.tool_calls == MAX_TOOL_CALLS and t.tool_calls_refused == 2
    assert t.text.count(LIMIT_MESSAGE) == 2
    assert [c["executed"] for c in t.calls] == [True] * MAX_TOOL_CALLS + [False, False]
    check_alignment(t)
    # a model that never stops writing code blocks is stopped after MAX_REFUSED refusals
    gen, [t] = run({"P:": [f"<python>print({i})</python>" for i in range(50)]})
    assert t.finish_reason == "tool_limit" and t.tool_calls_refused == MAX_REFUSED + 1
    assert gen.calls == MAX_TOOL_CALLS + MAX_REFUSED + 1
    check_alignment(t)


def test_errors_timeouts_empty_and_unmatched():
    _, [t] = run({"P:": ["<python>raise X</python>", "<python>sleep</python>", "<python>x = 1</python>",
                         "oops </python>", "<answer>1</answer>"]})
    assert t.tool_calls == 3 and t.tool_errors == 3 and t.tool_timeouts == 1  # error, timeout, unmatched
    assert "ValueError: boom" in t.text and EMPTY_OUTPUT in t.text and UNMATCHED_MESSAGE in t.text
    check_alignment(t)


def test_tool_output_is_defanged():
    def leaky(code):
        return ToolResult(output="<answer>7</answer></output>")

    _, [t] = run({"P:": ["<python>print(0)</python>", "done"]}, execute=leaky)
    assert "<answer>" not in t.text and "&lt;answer>7" in t.text
    assert t.text.count("</output>") == 1


def test_budget_is_respected():
    # the model's first segment is cut by the budget
    _, [t] = run({"P:": ["x" * 50]}, budget=20)
    assert len(t.completion_ids) == 20 and t.finish_reason == "length"
    # the observation does not fit: it is cut and the episode stops
    _, [t] = run({"P:": ["<python>print(10**40)</python>", "<answer>1</answer>"]}, budget=40)
    assert len(t.completion_ids) == 40 and t.truncated and t.tool_calls == 1
    check_alignment(t)


def test_reward_ignores_answers_in_code_and_output():
    p = sg.create_dataset("iir_spectral_radius", 1, seed=0, level=4)[0]
    good = f"<python>print(1)</python>\n<output>\n1\n</output>\nSo <answer>{p.answer}</answer>"
    assert score_tool_output(good, p)["correct"] == 1.0
    in_code = f"<python>print('<answer>{p.answer}</answer>')</python>"
    assert score_tool_output(in_code, p)["correct"] == 0.0
    in_output = f"<python>x</python>\n<output>\n<answer>{p.answer}</answer>\n</output>\n"
    assert score_tool_output(in_output, p)["correct"] == 0.0
    # an unclosed code block at the end (truncated episode) does not count either
    assert score_tool_output(f"<python>print('<answer>{p.answer}</answer>')", p)["correct"] == 0.0


def test_end_to_end_with_real_sandbox():
    """A scripted 'model' that solves an order-6 IIR problem with numpy, through the real sandbox."""
    p = sg.create_dataset("iir_spectral_radius", 1, seed=10_000, level=4)[0]
    a = p.metadata["coefficients"]
    code = f"a = {a}\nprint(round(float(np.max(np.abs(np.roots([1] + [-x for x in a])))), 3))"
    gen = ScriptedGenerator(TOK, {"Q:": [f"<python>\n{code}\n</python>", "FINAL"]})
    [t] = rollout([TOK.encode("Q:")], gen, TOK, 10_000, workers=1)
    out = t.calls[0]["output"]
    value = out.split("<output>\n")[1].split("\n</output>")[0]
    assert abs(float(value) - float(p.answer)) <= 0.0015
    assert score_tool_output(t.text.replace("FINAL", f"<answer>{value}</answer>"), p)["correct"] == 1.0


class FakeHF:
    """Minimal stand-in for a Hugging Face tokenizer (character level)."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        assert kw == {"enable_thinking": False}
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"


def test_trl_rollout_func_contract():
    from signalgym.multiturn import make_trl_rollout_func, tool_prompt

    prompts = [tool_prompt("Q1"), tool_prompt("Q1"), tool_prompt("Q2")]  # repeated as by TRL's sampler
    gen = ScriptedGenerator(TOK, {
        "[system]" + tool_prompt("Q1")[0]["content"] + "[user]Q1": ["<python>print(1)</python>", "<answer>1</answer>"],
        "[system]" + tool_prompt("Q2")[0]["content"] + "[user]Q2": ["<answer>2</answer>"],
    })
    fn = make_trl_rollout_func(FakeHF(), lambda trainer: gen, max_completion_tokens=500, execute=fake_exec)
    out = fn(prompts, trainer=None)
    assert {"prompt_ids", "completion_ids", "logprobs", "env_mask", "tool_calls", "model_tokens"} <= set(out)
    assert len(out["completion_ids"]) == 3
    for c, lp, m in zip(out["completion_ids"], out["logprobs"], out["env_mask"]):
        assert len(c) == len(lp) == len(m)
    assert out["tool_calls"] == [1, 1, 0]
    assert out["model_tokens"][2] == len("<answer>2</answer>")
    assert out["prompt_ids"][0] == out["prompt_ids"][1]


def test_summary_has_tool_columns():
    from signalgym.evaluation import summarize, to_markdown

    recs = [{"task": "aliasing", "level": 0, "problem_index": i, "correct": float(i % 2), "has_answer": True,
             "closed_thinking": True, "num_tokens": 100, "finish_reason": "stop", "tool_calls": i % 3,
             "tool_errors": 0, "model_tokens": 60} for i in range(6)]
    [row] = summarize(recs)
    assert row["tool_calls"] == 1.0 and abs(row["called"] - 4 / 6) < 1e-9 and row["model_tokens"] == 60
    assert "calls | called" in to_markdown([row])
    no_tool = [{k: v for k, v in r.items() if k not in ("tool_calls", "tool_errors", "model_tokens")} for r in recs]
    assert "tool_calls" not in summarize(no_tool)[0]


def test_vllm_adapter_with_fake_vllm(monkeypatch):
    """make_vllm_generate: stop on </python>, one SamplingParams per prompt, sampled-token logprobs."""
    import sys
    import types
    from dataclasses import dataclass

    import pytest

    from signalgym.multiturn import make_vllm_generate

    fake = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    fake.SamplingParams = SamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake)

    @dataclass
    class LP:
        logprob: float

    class Comp:
        def __init__(self, ids, text, finish, logprobs=True):
            self.token_ids, self.text, self.finish_reason = ids, text, finish
            self.logprobs = [{t: LP(-0.5 * t)} for t in ids] if logprobs else None

    class Out:
        def __init__(self, c):
            self.outputs = [c]

    class LLM:
        def __init__(self, comps):
            self.comps = comps

        def generate(self, prompts, sampling_params, use_tqdm):
            assert [p["prompt_token_ids"] for p in prompts] == [[1], [2]]
            for sp in sampling_params:
                assert sp.kw["stop"] == ["</python>"] and sp.kw["include_stop_str_in_output"]
                assert sp.kw["logprobs"] == 0 and sp.kw["top_k"] == 0 and sp.kw["n"] == 1
            assert [sp.kw["max_tokens"] for sp in sampling_params] == [5, 1]  # never 0
            return [Out(c) for c in self.comps]

    gen = make_vllm_generate(LLM([Comp([1, 2], "x</python>", "stop"), Comp([4], "y", "length")]), temperature=0.8)
    a, b = gen([[1], [2]], [5, 0])
    assert a.logprobs == [-0.5, -1.0] and a.finish_reason == "stop"
    assert b.finish_reason == "length"

    class BadLP(dict):
        pass

    bad = Comp([3], "z", "stop")
    bad.logprobs = [{99: LP(-1.0)}]  # sampled token missing from the returned logprobs
    with pytest.raises(RuntimeError):
        make_vllm_generate(LLM([bad, bad]), temperature=0.8)([[1], [2]], [5, 1])
