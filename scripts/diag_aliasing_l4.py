"""Classify aliasing level-4 errors by which step of the computation was skipped.
Only the first 30 eval problems are used, so every evaluation is compared on the same problems.

    python scripts/diag_aliasing_l4.py outputs/eval/Qwen3-1.7B-nothink-2048 outputs/eval/c-seed0-checkpoint-400-nothink-2048
"""
import json
import sys
from collections import Counter

import signalgym as sg
from signalgym.answers import parse_numbers
from signalgym.tasks.aliasing import fold

N = 30
probs = {p.metadata["index"]: p for p in sg.create_dataset("aliasing", N, seed=10_000, level=4)}
for d in sys.argv[1:]:
    c = Counter()
    for line in open(f"{d}/chunk_aliasing_L4.jsonl"):
        r = json.loads(line)
        if r["problem_index"] not in probs:
            continue
        m = probs[r["problem_index"]].metadata
        hi, lo = m["f0"] + m["carrier"], abs(m["f0"] - m["carrier"])
        got = sorted(parse_numbers(r["extracted"]) or []) if r["extracted"] else None
        if r["correct"] == 1:
            c["correct"] += 1
        elif r["finish_reason"] == "length":
            c["truncated"] += 1
        elif not got:
            c["no answer"] += 1
        elif got == sorted({fold(hi, m["fs"]), fold(lo, m["fs"])}):
            c["forgot decimation"] += 1
        elif got == sorted({hi % m["fs_eff"], lo % m["fs_eff"]}):
            c["forgot folding"] += 1
        elif got == [fold(m["f0"], m["fs_eff"])]:
            c["forgot mixing"] += 1
        elif len(got) != 2:
            c["wrong number of values"] += 1
        else:
            c["other error"] += 1
    n = sum(c.values())
    print(d.rstrip("/").split("/")[-1], f"(n={n})", {k: f"{v / n:.0%}" for k, v in c.most_common()})
