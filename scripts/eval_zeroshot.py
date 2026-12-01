"""Zero-shot evaluation of a chat model on SignalGym (difficulty calibration).

Generates with vLLM, scores strictly (only the text after </think> counts when
thinking is on) and writes results CHUNK BY CHUNK, one file per (task, level).
If the job is killed (time limit), resubmitting the same command resumes: chunks
already on disk are skipped.

    python scripts/eval_zeroshot.py --model Qwen/Qwen3-0.6B
    python scripts/eval_zeroshot.py --model Qwen/Qwen3-1.7B --tasks aliasing convolution
    python scripts/eval_zeroshot.py --backend dummy --n 10       # pipeline test, no GPU
    python scripts/eval_zeroshot.py --model Qwen/Qwen3-0.6B --summary-only

Eval problems use seed 10_000 by default, kept separate from any training seed.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import signalgym as sg
from signalgym.evaluation import read_jsonl, score_output, summarize, to_markdown

# Qwen3 recommended sampling settings
SAMPLING = {
    True: dict(temperature=0.6, top_p=0.95, top_k=20),   # thinking mode
    False: dict(temperature=0.7, top_p=0.8, top_k=20),   # non-thinking mode
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--tasks", nargs="*", default=None, help="default: all tasks")
    ap.add_argument("--levels", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=50, help="problems per (task, level)")
    ap.add_argument("--samples", type=int, default=4, help="completions per problem")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--no-think", action="store_true", help="disable Qwen3 thinking mode")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="completion budget; keep it equal to the GRPO training budget")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--backend", choices=["vllm", "dummy"], default="vllm")
    ap.add_argument("--adapter", default=None, help="LoRA checkpoint directory to evaluate on top of --model")
    ap.add_argument("--tag", default=None, help="name of the output folder (default: derived from model/adapter)")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild the summary from chunks")
    return ap.parse_args()


def make_vllm_generator(args, thinking):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    lora_kwargs, lora_req = {}, None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        rank = json.loads((Path(args.adapter) / "adapter_config.json").read_text())["r"]
        lora_kwargs = dict(enable_lora=True, max_lora_rank=max(16, rank), max_loras=1)
        lora_req = LoRARequest("adapter", 1, str(Path(args.adapter).resolve()))
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_tokens + 1024, enable_prefix_caching=True, seed=args.seed, **lora_kwargs)
    sp = SamplingParams(n=args.samples, max_tokens=args.max_tokens, seed=args.seed, **SAMPLING[thinking])

    def generate(problems):
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": p.question}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=thinking)
            for p in problems
        ]
        outs = llm.generate(prompts, sp, lora_request=lora_req)
        return [[(c.text, len(c.token_ids), c.finish_reason) for c in o.outputs] for o in outs]

    return generate


def make_dummy_generator(args, thinking):
    """Fake model: right half the time, sometimes truncated. Only for pipeline tests."""
    rnd = random.Random(0)

    def generate(problems):
        res = []
        for p in problems:
            comps = []
            for _ in range(args.samples):
                u = rnd.random()
                if u > 0.9:
                    comps.append(("<think>long reasoning that never ends", args.max_tokens, "length"))
                else:
                    think = "<think>reasoning</think>\n" if thinking else ""
                    ans = p.answer if u < 0.5 else "0"
                    comps.append((f"{think}<answer>{ans}</answer>", 50, "stop"))
            res.append(comps)
        return res

    return generate


def write_summary(out_dir: Path, tag: str, args) -> None:
    records = []
    for f in sorted(out_dir.glob("chunk_*.jsonl")):
        records += read_jsonl(f)
    rows = summarize(records)
    (out_dir / "summary.json").write_text(json.dumps({"args": vars(args), "rows": rows}, indent=2))
    table = to_markdown(rows)
    (out_dir / "summary.md").write_text(f"# {tag} (max_tokens={args.max_tokens})\n\n{table}\n")
    print(table, flush=True)


def main() -> None:
    args = parse_args()
    thinking = not args.no_think
    if args.tag:
        tag = args.tag
    else:
        tag = "dummy" if args.backend == "dummy" else args.model.split("/")[-1]
        if args.adapter:  # e.g. outputs/grpo/r1-baseline/checkpoint-100 -> r1-baseline-checkpoint-100
            tag = "-".join(Path(args.adapter).resolve().parts[-2:])
        tag += ("-think" if thinking else "-nothink") + f"-{args.max_tokens}"
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        write_summary(out_dir, tag, args)
        return

    tasks = args.tasks or sorted(sg.TASKS)
    todo = [(t, l) for t in tasks for l in args.levels
            if not (out_dir / f"chunk_{t}_L{l}.jsonl").exists()]
    print(f"{out_dir}: {len(todo)} chunks to run ({len(tasks) * len(args.levels) - len(todo)} already done)",
          flush=True)
    if not todo:
        write_summary(out_dir, tag, args)
        return

    gen = (make_vllm_generator if args.backend == "vllm" else make_dummy_generator)(args, thinking)
    for task, level in todo:
        t0 = time.time()
        problems = sg.create_dataset(task, args.n, seed=args.seed, level=level)
        outputs = gen(problems)
        path = out_dir / f"chunk_{task}_L{level}.jsonl"
        tmp = path.with_suffix(".tmp")
        ntok = 0
        with open(tmp, "w") as f:
            for p, comps in zip(problems, outputs):
                for j, (text, n, finish) in enumerate(comps):
                    ntok += n
                    r = {"task": task, "level": level, "problem_index": p.metadata["index"], "sample": j,
                         "answer": p.answer, "num_tokens": n, "finish_reason": finish,
                         **score_output(text, p, thinking), "output": text}
                    f.write(json.dumps(r) + "\n")
        tmp.rename(path)  # atomic: a killed job never leaves a half-written chunk
        acc = sum(r["correct"] for r in read_jsonl(path)) / (len(problems) * args.samples)
        dt = time.time() - t0
        print(f"[done] {task} L{level}: pass@1={acc:.2f}  {ntok:,} tokens in {dt / 60:.1f} min "
              f"({ntok / max(dt, 1e-9):,.0f} tok/s)", flush=True)

    write_summary(out_dir, tag, args)


if __name__ == "__main__":
    main()
