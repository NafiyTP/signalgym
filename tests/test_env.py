"""OpenEnv-style reset()/step() interface, single turn and with the Python tool."""

import pytest

import signalgym as sg
from signalgym.env import Action, SignalGymEnv
from signalgym.multiturn import LIMIT_MESSAGE, MAX_TOOL_CALLS, TOOL_SYSTEM_PROMPT
from signalgym.tools import ToolResult


def echo_exec(code):
    return ToolResult(output=f"ran {len(code)} chars")


def test_single_turn_episode():
    env = SignalGymEnv(cells="aliasing:0-1,iir_spectral_radius:2", seed=3)
    obs = env.reset()
    assert not obs.done and obs.reward is None
    assert obs.messages == [{"role": "user", "content": obs.text}]
    p = env.problem
    out = env.step(Action(f"thinking... <answer>{p.answer}</answer>"))
    assert out.done and out.reward == 1.0 and out.metadata["answer"] == p.answer
    with pytest.raises(RuntimeError):
        env.step("again")
    env.reset()
    assert env.step("<answer>-12345</answer>").reward == 0.0
    assert env.state.step_count == 1 and env.state.done


def test_reset_filters_and_determinism():
    a = SignalGymEnv(cells="aliasing:0-4", seed=5)
    b = SignalGymEnv(cells="aliasing:0-4", seed=5)
    qa = [a.reset().text for _ in range(5)]
    qb = [b.reset().text for _ in range(5)]
    assert qa == qb and len(set(qa)) == 5
    obs = a.reset(task="aliasing", level=3)
    assert obs.metadata["level"] == 3 and a.state.level == 3
    # a cell outside the configured ones can still be requested explicitly
    obs = a.reset(task="convolution", level=0)
    assert a.state.task == "convolution"
    with pytest.raises(ValueError):
        a.reset(task="convolution")


def test_training_env_never_serves_eval_problems():
    env = SignalGymEnv(cells="convolution:0", seed=0)  # small problem space
    eval_q = {p.question for p in sg.create_dataset("convolution", 200, seed=10_000, level=0)}
    served = {env.reset().text for _ in range(100)}
    assert not served & eval_q


def test_tool_episode_with_fake_executor():
    env = SignalGymEnv(cells="iir_spectral_radius:4", seed=1, tool=True, execute=echo_exec)
    obs = env.reset()
    assert obs.messages[0] == {"role": "system", "content": TOOL_SYSTEM_PROMPT}
    out = env.step("Let me compute. <python>\nprint(1)\n</python>")
    assert not out.done and out.reward is None and out.metadata["executed"]
    assert out.text == "\n<output>\nran 8 chars\n</output>\n"
    out = env.step(f"So <answer>{env.problem.answer}</answer>")
    assert out.done and out.reward == 1.0 and out.metadata["tool_calls"] == 1
    assert "<output>" in env.state.transcript


def test_tool_episode_limit_and_answer_in_output_not_counted():
    def leak(code):
        return ToolResult(output="<answer>0.5</answer>")

    env = SignalGymEnv(cells="iir_spectral_radius:0", seed=2, tool=True, execute=leak)
    env.reset()
    for i in range(MAX_TOOL_CALLS):
        assert env.step(f"<python>print({i})</python>").metadata["executed"]
    out = env.step("<python>print(9)</python>")
    assert LIMIT_MESSAGE in out.text and not out.metadata["executed"]
    assert env.state.tool_calls == MAX_TOOL_CALLS and env.state.tool_calls_refused == 1
    # the tool printed an answer tag: it is defanged and does not count
    out = env.step("done")
    assert out.done and out.reward == 0.0 and out.metadata["has_answer"] is False


def test_tool_episode_with_real_sandbox():
    env = SignalGymEnv(cells="ar_yule_walker:3", seed=4, tool=True)
    env.reset()
    given = env.problem.metadata["given"]
    code = (f"from scipy.linalg import solve_toeplitz\ng = np.array({given})\n"
            "print(', '.join(f'{v:.3f}' for v in solve_toeplitz(g[:3], g[1:4])))")
    out = env.step(f"<python>\n{code}\n</python>")
    value = out.text.split("<output>\n")[1].split("\n</output>")[0]
    final = env.step(f"<answer>{value}</answer>")
    assert final.reward == 1.0
