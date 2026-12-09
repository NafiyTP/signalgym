import json

import signalgym as sg
from signalgym.training import DEFAULT_TRAIN_CELLS, build_rows, make_correctness_reward, parse_cells


def test_parse_cells():
    assert parse_cells("aliasing:0-2,convolution:1,3") == [
        ("aliasing", 0), ("aliasing", 1), ("aliasing", 2), ("convolution", 1), ("convolution", 3)]
    assert len(parse_cells(DEFAULT_TRAIN_CELLS)) == 12


def test_rows_mixture_and_disjoint_from_eval():
    cells = parse_cells(DEFAULT_TRAIN_CELLS)
    rows = build_rows(cells, 600, seed=0)
    assert len(rows) == 600
    seen = {(r["task"], r["level"]) for r in rows}
    assert seen == set(cells)
    eval_q = {p.question for t, l in cells for p in sg.create_dataset(t, 50, seed=10_000, level=l)}
    assert not eval_q & {r["prompt"][0]["content"] for r in rows}


def test_reward_matches_verifier_and_logs():
    rows = build_rows(parse_cells("aliasing:0,iir_spectral_radius:1"), 20, seed=1)
    good = [[{"role": "assistant", "content": f"so <answer>{r['answer']}</answer>"}] for r in rows]
    bad = [[{"role": "assistant", "content": "<answer>-1</answer>"}] for r in rows]
    logged = {}
    fn = make_correctness_reward()
    kw = {k: [r[k] for r in rows] for k in ("answer", "task", "meta")}
    assert fn(prompts=None, completions=good, log_metric=logged.__setitem__, **kw) == [1.0] * 20
    assert logged["format_ok"] == 1.0 and logged["acc/aliasing"] == 1.0
    assert fn(prompts=None, completions=bad, **kw) == [0.0] * 20
    # plain-string completions are accepted too
    assert fn(prompts=None, completions=[c[0]["content"] for c in good], **kw) == [1.0] * 20


# ---------------------------------------------------------------- length control

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from signalgym.training import is_truncated, make_overlong_penalty, overlong_penalty  # noqa: E402


def test_overlong_penalty_shape():
    assert overlong_penalty(100, 2048, 512) == 0.0
    assert overlong_penalty(1536, 2048, 512) == 0.0
    assert overlong_penalty(1792, 2048, 512) == -0.5
    assert overlong_penalty(2048, 2048, 512) == -1.0
    assert overlong_penalty(3000, 2048, 512) == -1.0
    assert overlong_penalty(2048, 2048, 0) == 0.0 and overlong_penalty(2049, 2048, 0) == -1.0


def test_overlong_penalty_matches_trl():
    rewards = pytest.importorskip("trl.rewards")
    ids = [[1] * n for n in (10, 80, 81, 90, 99, 100, 101, 150)]
    ref = rewards.get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)(completion_ids=ids)
    ours = make_overlong_penalty(100, 20)(prompts=None, completions=None, completion_ids=ids)
    assert ours == pytest.approx(ref)


def test_overlong_reward_function_logs():
    logged = {}
    fn = make_overlong_penalty(100, 20, factor=0.5)
    out = fn(prompts=None, completions=None, completion_ids=[[1] * 50, [1] * 90, [1] * 100],
             log_metric=logged.__setitem__)
    assert out == [0.0, -0.25, -0.5]
    assert logged["overlong/penalised_frac"] == pytest.approx(2 / 3)


def test_per_cell_length_and_truncation_logs():
    rows = build_rows(parse_cells("aliasing:0,iir_spectral_radius:1"), 8, seed=1)
    comps = [f"<answer>{r['answer']}</answer>" for r in rows]
    eos = 99
    # completion i: length 10*(i+1); the last two end without EOS (truncated)
    ids = [[1] * (10 * (i + 1) - 1) + ([eos] if i < 6 else [1]) for i in range(8)]
    logged = {}
    fn = make_correctness_reward(max_completion_length=80, eos_token_ids={eos})
    kw = {k: [r[k] for r in rows] for k in ("answer", "task", "meta", "level")}
    fn(prompts=None, completions=comps, completion_ids=ids, log_metric=logged.__setitem__, **kw)
    assert logged["all/length"] == pytest.approx(45.0)
    assert logged["all/truncated"] == pytest.approx(0.25)
    for cell in {f"{r['task']}_L{r['level']}" for r in rows}:
        assert f"cell/{cell}/length" in logged and f"cell/{cell}/truncated" in logged
        assert logged[f"cell/{cell}/acc"] == 1.0
    expect = {}
    for r, i in zip(rows, ids):
        expect.setdefault(f"{r['task']}_L{r['level']}", []).append(len(i))
    for cell, lens in expect.items():
        assert logged[f"cell/{cell}/length"] == pytest.approx(sum(lens) / len(lens))


def test_is_truncated():
    assert is_truncated([1, 2, 7], None, {7}) is False
    assert is_truncated([1, 2, 3], None, {7}) is True
    assert is_truncated([1] * 10, 10) is True and is_truncated([1] * 9, 10) is False
    assert is_truncated([], 10) is False


def test_train_script_penalty_off_by_default():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_grpo

    args = train_grpo.parse_args(["--run-name", "x"])
    assert args.overlong_cache == 0
    assert len(train_grpo.build_reward_funcs(args)) == 1
    args = train_grpo.parse_args(["--run-name", "x", "--overlong-cache", "512"])
    funcs = train_grpo.build_reward_funcs(args)
    assert len(funcs) == 2
    assert funcs[1](prompts=None, completions=None, completion_ids=[[1] * 2048]) == [-1.0]
