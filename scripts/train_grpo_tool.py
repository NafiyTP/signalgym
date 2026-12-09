"""GRPO training with a Python tool (tool-use condition, design in docs/tool_use.md).

Same recipe as scripts/train_grpo.py (LoRA r=32, DAPO loss, beta=0, 16 prompts x 8
completions per step, binary verifier reward), with a multi-turn rollout: the model may
write <python>...</python>, the sandbox runs it and <output>...</output> is appended, up
to 4 calls. Plugged into TRL 1.17 through `rollout_func` (experimental API); tool tokens
are excluded from the loss through `env_mask`.

vLLM must run inside the trainer (colocate mode): the rollout calls
`trainer.vllm_generation.llm` directly. Launch through slurm/grpo_tool.sbatch.

    python scripts/train_grpo_tool.py --run-name t-smoke --max-steps 5 --train-size 200 --save-steps 5
    python scripts/train_grpo_tool.py --run-name t-seed0 --seed 0
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `import train_grpo`

import train_grpo as base  # noqa: E402

from signalgym.multiturn import MAX_TOOL_CALLS, make_trl_rollout_func, make_vllm_generate  # noqa: E402
from signalgym.training import (DEFAULT_TRAIN_CELLS, build_tool_rows, make_correctness_reward,  # noqa: E402
                                make_overlong_penalty, parse_cells)

# Training cells for the tool condition. Default: the no-tool cells plus the cells that are at 0
# without a tool but solvable in a few lines of numpy (tests/test_tool_solvability.py), so that the
# tool has something to be useful for. To be revised after the zero-shot calibration with the tool.
DEFAULT_TOOL_TRAIN_CELLS = DEFAULT_TRAIN_CELLS + ",iir_spectral_radius:2-3,dominant_frequency:2-3,ar_yule_walker:1-3"


def parse_args():
    ap = base.build_parser()
    ap.set_defaults(out="outputs/grpo_tool", vllm_mode="colocate", max_completion_length=3072,
                    cells=DEFAULT_TOOL_TRAIN_CELLS, batch_size=2, grad_accum=64)
    ap.add_argument("--max-tool-calls", type=int, default=MAX_TOOL_CALLS)
    ap.add_argument("--tool-workers", type=int, default=int(os.environ.get("SIGNALGYM_TOOL_WORKERS", "4")),
                    help="parallel sandbox processes (one per CPU of the job)")
    ap.add_argument("--vllm-max-model-len", type=int, default=4096,
                    help="prompt (< 800 tokens with the system prompt) + completion budget")
    args = ap.parse_args()
    if args.vllm_mode != "colocate" and not args.debug_cpu:
        ap.error("the tool rollout needs vLLM inside the trainer: use --vllm-mode colocate")
    return args


def make_debug_generate(tokenizer):
    """--debug-cpu: no vLLM; a scripted policy (one tool call, then an answer) with the real tokenizer.

    Exercises the whole TRL path (rollout_func contract, env_mask, reward kwargs, logging,
    LoRA update) on CPU. The sampled tokens are not from the model, so the loss is meaningless.
    """
    from signalgym.multiturn import TOOL_CLOSE, TOOL_SYSTEM_PROMPT, GenOutput, HFTokenizer

    tok = HFTokenizer(tokenizer)
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    segments = ["Let me compute.\n<python>\nprint(np.max(np.abs(np.roots([1, -0.5, 0.06]))))\n</python>",
                "So the radius is <answer>0.3</answer>"]

    def generate(prompts, max_tokens):
        res = []
        for ids, m in zip(prompts, max_tokens):
            turn = tok.decode(ids).count(TOOL_CLOSE) - TOOL_SYSTEM_PROMPT.count(TOOL_CLOSE)
            seg = segments[min(turn, 1)]
            out = tok.encode(seg) + ([] if seg.endswith(TOOL_CLOSE) else [eos])
            finish = "length" if len(out) > m else "stop"
            out = out[:m]
            res.append(GenOutput(token_ids=out, text=tok.decode(out), logprobs=[-1.0] * len(out),
                                 finish_reason=finish))
        return res

    return generate


def main() -> None:
    args = parse_args()
    os.environ["SIGNALGYM_TOOL_WORKERS"] = str(args.tool_workers)
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out_dir = base.prepare_output(args)
    cells = parse_cells(args.cells)
    dataset = Dataset.from_list(build_tool_rows(cells, args.train_size, args.seed))
    print(f"{len(dataset)} training problems over {len(cells)} cells: {cells}", flush=True)

    cfg = base.build_config(args, out_dir)
    cfg.update(vllm_max_model_length=args.vllm_max_model_len)
    config = GRPOConfig(**cfg)

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    eos_ids = {i for i in (tokenizer.eos_token_id, tokenizer.pad_token_id,
                           tokenizer.convert_tokens_to_ids("<|im_end|>")) if i is not None}

    def get_generate(trainer):
        if args.debug_cpu:
            return make_debug_generate(tokenizer)
        vg = trainer.vllm_generation  # same sampling settings as TRL's own generation (IS correction stays exact)
        return make_vllm_generate(vg.llm, temperature=vg.temperature, top_p=vg.top_p, top_k=vg.top_k or 0,
                                  min_p=vg.min_p or 0.0)

    rollout_func = make_trl_rollout_func(
        tokenizer, get_generate, max_completion_tokens=args.max_completion_length,
        max_calls=args.max_tool_calls, chat_template_kwargs={"enable_thinking": args.thinking},
        workers=args.tool_workers,
    )
    reward_funcs = [make_correctness_reward(thinking=args.thinking, tool=True,
                                            max_completion_length=args.max_completion_length,
                                            eos_token_ids=eos_ids)]
    if getattr(args, "overlong_cache", 0):
        reward_funcs.append(make_overlong_penalty(args.max_completion_length, args.overlong_cache,
                                                  args.overlong_factor))

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=reward_funcs,
        args=config,
        train_dataset=dataset,
        peft_config=base.build_peft(args),
        processing_class=tokenizer,
        rollout_func=rollout_func,
    )
    base.train(trainer, out_dir)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
    main()
