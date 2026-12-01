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
