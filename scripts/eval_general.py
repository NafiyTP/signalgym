"""General-capability check: did GRPO on SignalGym hurt (or help) general maths?

Evaluates a model, optionally with a LoRA adapter, on GSM8K (test, 1319 problems) and
MATH-500, greedy decoding, non-thinking mode, same prompt for every model. Results are
written per problem, so base and trained models can be compared problem by problem.

    # 1. once, on the login node (compute nodes may have no internet)
    python scripts/eval_general.py --download
    # 2. on a GPU
    python scripts/eval_general.py --tag base
    python scripts/eval_general.py --tag c-seed1-400 --adapter outputs/grpo/c-seed1/checkpoint-400
    # 3. paired comparison
    python scripts/eval_general.py --compare base c-seed1-400
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

DATA = Path("data/general")
OUT = Path("outputs/general")
PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
BENCHES = ("gsm8k", "math500")


# ----------------------------------------------------------------------------- data
def download() -> None:
    from datasets import load_dataset

    DATA.mkdir(parents=True, exist_ok=True)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    with open(DATA / "gsm8k.jsonl", "w") as f:
        for i, r in enumerate(gsm):
            f.write(json.dumps({"id": i, "question": r["question"],
                                "answer": r["answer"].split("####")[-1].strip().replace(",", "")}) + "\n")
    m5 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    with open(DATA / "math500.jsonl", "w") as f:
        for i, r in enumerate(m5):
            f.write(json.dumps({"id": i, "question": r["problem"], "answer": r["answer"],
                                "subject": r["subject"], "level": r["level"]}) + "\n")
    print(f"wrote {len(gsm)} GSM8K and {len(m5)} MATH-500 problems to {DATA}/")


def load_bench(name: str) -> list[dict]:
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl")]


# ----------------------------------------------------------------------------- scoring
def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def _num(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s).strip()
    try:
        return float(s)
    except ValueError:
        m = re.findall(r"-?\d+(?:\.\d+)?", s)
        return float(m[-1]) if len(m) == 1 else None


def score_gsm8k(text: str, gold: str) -> int:
    pred = last_boxed(text)
    if pred is None:  # fallback: last number in the text
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        pred = nums[-1] if nums else None
    v = _num(pred) if pred is not None else None
    return int(v is not None and abs(v - float(gold)) < 1e-6)


def score_math(text: str, gold: str) -> int:
    pred = last_boxed(text)
    if pred is None:
        return 0
    try:
        from math_verify import parse, verify

        return int(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except ImportError:  # crude fallback: normalised string match
        norm = lambda s: re.sub(r"\s|\\left|\\right|\\!|\\,", "", s).replace("dfrac", "frac")  # noqa: E731
        return int(norm(pred) == norm(gold))


SCORERS = {"gsm8k": score_gsm8k, "math500": score_math}


# ----------------------------------------------------------------------------- generation
def evaluate(args) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    kw, lora = {}, None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        rank = json.loads((Path(args.adapter) / "adapter_config.json").read_text())["r"]
        kw = dict(enable_lora=True, max_lora_rank=max(16, rank), max_loras=1)
        lora = LoRARequest("adapter", 1, str(Path(args.adapter).resolve()))
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_tokens + 1024, seed=0, **kw)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=args.max_tokens)
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for bench in args.benches:
        f = out_dir / f"{bench}.jsonl"
        if f.exists():
            print(f"{f} exists, skipping")
            continue
        items = load_bench(bench)
        prompts = [tok.apply_chat_template([{"role": "user", "content": it["question"] + PROMPT_SUFFIX}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for it in items]
        outs = llm.generate(prompts, sp, lora_request=lora)
        rows = []
        for it, o in zip(items, outs):
            c = o.outputs[0]
            rows.append({"id": it["id"], "correct": SCORERS[bench](c.text, it["answer"]),
                         "boxed": last_boxed(c.text) is not None, "n_tokens": len(c.token_ids),
                         "finish_reason": c.finish_reason, "gold": it["answer"], "text": c.text})
        tmp = f.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.rename(f)
        acc = np.mean([r["correct"] for r in rows])
        print(f"{args.tag} {bench}: {acc:.3f} (n={len(rows)})", flush=True)


# ----------------------------------------------------------------------------- comparison
def compare(base_tag: str, new_tags: list[str]) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from compare_eval import paired_ci

    print(f"{'bench':9} {'model':18} {'n':>5} {'base':>6} {'new':>6}   delta [95% CI]   trunc  boxed")
    for bench in BENCHES:
        fb = OUT / base_tag / f"{bench}.jsonl"
        if not fb.exists():
            continue
        b = {r["id"]: r for r in map(json.loads, open(fb))}
        for tag in new_tags:
            fn = OUT / tag / f"{bench}.jsonl"
            if not fn.exists():
                continue
            n = {r["id"]: r for r in map(json.loads, open(fn))}
            ids = sorted(set(b) & set(n))
            a = np.array([b[i]["correct"] for i in ids], float)
            c = np.array([n[i]["correct"] for i in ids], float)
            lo, hi = paired_ci(a, c)
            trunc = np.mean([n[i]["finish_reason"] == "length" for i in ids])
            boxed = np.mean([n[i]["boxed"] for i in ids])
            star = "*" if lo > 0 or hi < 0 else " "
            print(f"{bench:9} {tag:18} {len(ids):5d} {a.mean():6.3f} {c.mean():6.3f}   "
                  f"{c.mean() - a.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{star} {trunc:5.1%} {boxed:6.1%}")
    print("* = 95% CI excludes 0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--compare", nargs="+", metavar="TAG", help="base tag, then tags to compare")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--benches", nargs="*", default=list(BENCHES))
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    args = ap.parse_args()
    if args.download:
        download()
    elif args.compare:
        compare(args.compare[0], args.compare[1:])
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
