"""Correctness tests.

Each task is checked against an INDEPENDENT implementation (scipy / brute-force
simulation), not against its own generator code.
"""

import numpy as np
import pytest

import signalgym as sg
from signalgym.answers import extract_answer, parse_list, parse_scalar

scipy_signal = pytest.importorskip("scipy.signal")

LEVELS = range(5)
N_PER_LEVEL = 25


def _wrap(a: str) -> str:
    return f"Some reasoning...\n<answer>{a}</answer>"


# ---------------------------------------------------------------- generic properties
@pytest.mark.parametrize("name", sorted(sg.TASKS))
def test_reference_answer_scores_one(name):
    for lvl in LEVELS:
        for p in sg.create_dataset(name, N_PER_LEVEL, seed=123, level=lvl):
            assert sg.score(_wrap(p.answer), p) == 1.0


@pytest.mark.parametrize("name", sorted(sg.TASKS))
def test_deterministic(name):
    a = sg.create_dataset(name, 10, seed=5, levels=[0, 2, 4])
    b = sg.create_dataset(name, 10, seed=5, levels=[0, 2, 4])
    assert [p.to_dict() for p in a] == [p.to_dict() for p in b]
    c = sg.create_dataset(name, 10, seed=6, levels=[0, 2, 4])
    assert [p.question for p in a] != [p.question for p in c]


@pytest.mark.parametrize("name", sorted(sg.TASKS))
def test_levels_are_not_correlated(name):
    q0 = sg.create_dataset(name, 5, seed=1, level=0)
    q1 = sg.create_dataset(name, 5, seed=1, level=1)
    assert all(a.answer != b.answer or a.question != b.question for a, b in zip(q0, q1))


@pytest.mark.parametrize("name", sorted(sg.TASKS))
def test_hedging_and_bad_format_score_zero(name):
    for p in sg.create_dataset(name, 10, seed=9, levels=list(LEVELS)):
        assert sg.score(p.answer, p) == 0.0  # no <answer> tags
        assert sg.score("<answer></answer>", p) == 0.0
        assert sg.score(_wrap(p.answer + ", " + p.answer), p) == 0.0  # extra values
        assert sg.score(_wrap("I don't know"), p) == 0.0


def test_last_answer_block_is_used():
    p = sg.create_dataset("convolution", 1, seed=0, level=0)[0]
    assert sg.score(f"<answer>{p.answer}</answer> wait, actually <answer>0, 0</answer>", p) == 0.0
    assert sg.score(f"<answer>0, 0</answer> no: <answer>{p.answer}</answer>", p) == 1.0


def test_parsing():
    assert extract_answer("x \\boxed{\\frac{1}{2}} y") == "\\frac{1}{2}"
    assert parse_scalar("f = 125 Hz") == 125
    assert parse_scalar("−0.5") == -0.5
    assert parse_scalar("3/4") == 0.75
    assert parse_scalar("1, 2") is None
    assert parse_list("1, -2, 3.5", 3) == [1, -2, 3.5]
    assert parse_list("1, 2", 3) is None


# ---------------------------------------------------------------- independent checks
def _apparent_by_simulation(p):
    """Simulate sampling at a very fine grid of the *final* sequence and read the FFT peaks."""
    m = p.metadata
    fs, M, fc, f0 = m["fs"], m["decimation"], m["carrier"], m["f0"]
    fs_eff = fs // M
    n = np.arange(fs_eff)  # exactly 1 second of the final sequence -> 1 Hz bins
    t = n * M / fs
    x = np.cos(2 * np.pi * f0 * t)
    if fc is not None:
        x = x * np.cos(2 * np.pi * fc * t)
    mag = np.abs(np.fft.rfft(x))
    return sorted(int(k) for k in np.nonzero(mag > 0.2 * mag.max())[0])


def test_aliasing_matches_simulation():
    for lvl in LEVELS:
        for p in sg.create_dataset("aliasing", N_PER_LEVEL, seed=3, level=lvl):
            assert _apparent_by_simulation(p) == [int(v) for v in p.answer.split(",")]


def test_dominant_frequency_matches_fft():
    for lvl in LEVELS:
        for p in sg.create_dataset("dominant_frequency", N_PER_LEVEL, seed=3, level=lvl):
            x = np.array(parse_list(p.question.split("x = ")[1].split("]")[0], p.metadata["N"]))
            N, fs = len(x), p.metadata["fs"]
            est = 2 * np.abs(np.fft.rfft(x)) / N
            k = 1 + int(np.argmax(est[1 : N // 2]))
            f_true, a_true = (float(v) for v in p.answer.split(","))
            assert k * fs / N == f_true
            assert abs(est[k] - a_true) <= 0.1 * a_true


def test_iir_radius_matches_scipy():
    for lvl in LEVELS:
        for p in sg.create_dataset("iir_spectral_radius", N_PER_LEVEL, seed=3, level=lvl):
            a = np.array(p.metadata["coefficients"])
            _, poles, _ = scipy_signal.tf2zpk([1.0], np.concatenate([[1.0], -a]))
            assert abs(np.max(np.abs(poles)) - float(p.answer)) < 0.0006


def test_convolution_matches_scipy():
    for lvl in LEVELS:
        for p in sg.create_dataset("convolution", N_PER_LEVEL, seed=3, level=lvl):
            m = p.metadata
            target = [int(v) for v in p.answer.split(",")]
            if "x" in m:
                ref = scipy_signal.convolve(m["x"], m["h"], method="direct")
            else:
                imp = np.zeros(len(target))
                imp[0] = 1
                ref = scipy_signal.lfilter(m["b"], np.concatenate([[1], -np.array(m["a"])]), imp)
            assert np.allclose(ref, target)


def test_yule_walker_recovers_true_parameters():
    from scipy.linalg import solve_toeplitz

    for lvl in LEVELS:
        for p in sg.create_dataset("ar_yule_walker", N_PER_LEVEL, seed=3, level=lvl):
            m = p.metadata
            g, k = np.array(m["given"]), m["order"]
            phi = solve_toeplitz(g[:k], g[1 : k + 1])
            target = [float(v) for v in p.answer.split(",")]
            assert np.allclose(phi, target[:k], atol=0.0006)
            assert np.allclose(phi, m["phi_true"], atol=0.005)
            if m["with_variance"]:
                assert abs(target[k] - m["sigma2_true"]) < 0.02 * m["sigma2_true"] + 0.005


def test_anomaly_hard_levels_defeat_extreme_value_heuristic():
    for lvl in (2, 3, 4):
        for p in sg.create_dataset("anomaly_index", N_PER_LEVEL, seed=3, level=lvl):
            x = np.array(parse_list(p.question.split("x = ")[1].split("]")[0], p.metadata["N"]))
            assert int(np.argmax(np.abs(x - np.median(x)))) != int(p.answer)


# ---------------------------------------------------------------- evaluation helpers
def test_evaluation_scoring_is_strict_with_thinking():
    from signalgym.evaluation import pass_at_k, score_output

    p = sg.create_dataset("aliasing", 1, seed=0, level=0)[0]
    ok = f"<think>maybe 3</think>\n<answer>{p.answer}</answer>"
    assert score_output(ok, p, thinking=True)["correct"] == 1.0
    # an answer written inside an unfinished thinking block does not count
    truncated = f"<think>so the answer is <answer>{p.answer}</answer> wait"
    assert score_output(truncated, p, thinking=True)["correct"] == 0.0
    assert abs(pass_at_k(4, 1, 1) - 0.25) < 1e-9 and pass_at_k(4, 0, 4) == 0.0
