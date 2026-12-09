"""GRPO training on SignalGym with TRL + LoRA, generation on a separate vLLM server.

Designed for 2x RTX 3090 (24 GB): GPU 0 runs `trl vllm-serve`, GPU 1 trains.
Launch through slurm/grpo.sbatch, which starts both. Resumable: if the output
directory already contains checkpoints, training restarts from the last one.

    python scripts/train_grpo.py --run-name r1-baseline
    python scripts/train_grpo.py --run-name lr5e-5 --lr 5e-5 --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from signalgym.training import (DEFAULT_TRAIN_CELLS, build_rows, make_correctness_reward, make_overlong_penalty,
                                parse_cells)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", default="outputs/grpo")
    ap.add_argument("--cells", default=DEFAULT_TRAIN_CELLS, help="task:levels,... (see signalgym.training)")
    ap.add_argument("--train-size", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0, help="data + training seed (eval uses 10_000)")
    ap.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking mode (default: off)")
    # optimisation
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=4, help="completions per micro-batch on the training GPU")
    ap.add_argument("--grad-accum", type=int, default=32, help="micro-batches per optimizer step")
    # GRPO
    ap.add_argument("--num-generations", type=int, default=8, help="group size G")
    ap.add_argument("--max-completion-length", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--loss-type", default="dapo", choices=["grpo", "dr_grpo", "dapo"])
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient (0 = no reference model)")
    # length control (off by default)
    ap.add_argument("--overlong-cache", type=int, default=0,
                    help="DAPO soft overlong penalty: penalise linearly (0 to -factor) the last N tokens of the "
                         "budget, -factor if truncated. 0 = off (default). DAPO used 4096 of 20480; e.g. 512 of 2048")
    ap.add_argument("--overlong-factor", type=float, default=1.0, help="scale of the overlong penalty")
    # infra
    ap.add_argument("--vllm-mode", default="server", choices=["server", "colocate"],
                    help="server: separate vLLM process on another GPU; colocate: vLLM inside the trainer, same GPU")
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.35, help="colocate only: GPU fraction given to vLLM")
    ap.add_argument("--vllm-host", default="127.0.0.1")
    ap.add_argument("--vllm-port", type=int, default=8000)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--logging-steps", type=int, default=1)
    ap.add_argument("--report-to", default="tensorboard", help="tensorboard | wandb | none")
    ap.add_argument("--debug-cpu", action="store_true",
                    help="tiny-model smoke test on CPU: no vLLM server, no bf16 (generation by transformers)")
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def last_checkpoint(out_dir: Path):
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(ckpts[-1]) if ckpts else None


def build_config(args: argparse.Namespace, out_dir: Path) -> dict:
    """GRPOConfig keyword arguments shared by the no-tool and tool conditions."""
    cfg = dict(
        output_dir=str(out_dir),
        run_name=args.run_name,
        seed=args.seed,
        # optimisation
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        bf16=True,
        max_grad_norm=1.0,
        # GRPO
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=1.0,  # plain temperature sampling: keeps TRL's vLLM importance-sampling correction exact
        loss_type=args.loss_type,
        beta=args.beta,
        chat_template_kwargs={"enable_thinking": args.thinking},
        # generation on the vLLM server (GPU 0)
        use_vllm=True,
        vllm_mode=args.vllm_mode,
        vllm_server_host=args.vllm_host,
        vllm_server_port=args.vllm_port,
        vllm_gpu_memory_utilization=args.vllm_gpu_mem,
        vllm_max_model_length=4096,
        # logging / checkpoints
        logging_steps=args.logging_steps,
        log_completions=True,
        num_completions_to_print=2,
        report_to=[] if args.report_to == "none" else [args.report_to],
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=None,  # keep all LoRA checkpoints (small) for the learning-curve evaluation
    )
    if args.debug_cpu:
        cfg.update(use_vllm=False, bf16=False, use_cpu=True, gradient_checkpointing=False)
    return cfg


def build_peft(args: argparse.Namespace):
    from peft import LoraConfig

    return LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )


def eos_token_ids(model: str) -> set[int]:
    """End-of-turn ids, to tell truncated completions apart in the per-cell logs."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    ids = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    return {i for i in ids if isinstance(i, int) and i >= 0 and i != tok.unk_token_id}


def build_reward_funcs(args: argparse.Namespace, eos_ids=None, tool: bool = False) -> list:
    """Verifier reward (+ per-cell accuracy, length and truncation logs), plus the optional overlong penalty."""
    funcs = [make_correctness_reward(thinking=args.thinking, tool=tool,
                                     max_completion_length=args.max_completion_length, eos_token_ids=eos_ids)]
    if args.overlong_cache > 0:
        funcs.append(make_overlong_penalty(args.max_completion_length, args.overlong_cache, args.overlong_factor))
    return funcs


def prepare_output(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))
    return out_dir


def train(trainer, out_dir: Path) -> None:
    resume = last_checkpoint(out_dir)
    print(f"resume from: {resume}", flush=True)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(out_dir / "final"))


def main() -> None:
    args = parse_args()
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    out_dir = prepare_output(args)
    cells = parse_cells(args.cells)
    dataset = Dataset.from_list(build_rows(cells, args.train_size, args.seed))
    print(f"{len(dataset)} training problems over {len(cells)} cells: {cells}", flush=True)

    config = GRPOConfig(**build_config(args, out_dir))
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=build_reward_funcs(args, eos_token_ids(args.model)),
        args=config,
        train_dataset=dataset,
        peft_config=build_peft(args),
    )
    train(trainer, out_dir)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
