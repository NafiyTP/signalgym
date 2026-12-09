"""SignalGym demo: a random signal-processing problem, solved live by Qwen3-1.7B
with or without the GRPO LoRA adapter, then checked by the exact verifier."""

import random
from threading import Thread

import os

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

import signalgym as sg

BASE = "Qwen/Qwen3-1.7B"
ADAPTER = "yifanbg/signalgym-qwen3-1.7b-grpo"
try:  # ZeroGPU Spaces: a GPU is attached only while a @spaces.GPU function runs
    import spaces

    gpu = spaces.GPU(duration=120)
    ZERO_GPU = bool(os.environ.get("SPACES_ZERO_GPU"))
except ImportError:  # plain CPU / GPU machine
    gpu = lambda f: f  # noqa: E731
    ZERO_GPU = False
DEVICE = "cuda" if ZERO_GPU or torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

tok = AutoTokenizer.from_pretrained(BASE)
# load everything on CPU first; ZeroGPU only allows the final .to("cuda") at startup
base_model = AutoModelForCausalLM.from_pretrained(BASE, dtype=DTYPE, device_map="cpu")
model = PeftModel.from_pretrained(base_model, ADAPTER, torch_device="cpu")
model.to(DEVICE).eval()

TASKS = sorted(sg.TASKS)


def new_problem(task, level):
    p = sg.create_dataset(task, 1, seed=random.randint(20_000, 10**9), level=int(level))[0]
    return p.question, p, "", ""


@gpu
def solve(question, problem, use_adapter, max_tokens):
    if problem is None:
        yield "Generate a problem first.", ""
        return
    prompt = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    inputs = tok(prompt, return_tensors="pt").to(DEVICE)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**inputs, streamer=streamer, max_new_tokens=int(max_tokens), do_sample=True,
                  temperature=0.7, top_p=0.8, top_k=20)

    def run():
        with torch.no_grad():
            if use_adapter:
                model.generate(**kwargs)
            else:
                with model.disable_adapter():
                    model.generate(**kwargs)

    Thread(target=run).start()
    text = ""
    for chunk in streamer:
        text += chunk
        yield text, ""
    ok = sg.score(text, problem) == 1.0
    verdict = (f"### {'✅ Correct' if ok else '❌ Incorrect'}\n"
               f"Reference answer: `{problem.answer}`")
    yield text, verdict


with gr.Blocks(title="SignalGym demo") as demo:
    gr.Markdown(
        "# SignalGym: a 1.7B model trained with RL on signal processing\n"
        "Pick a task and a difficulty, generate a fresh problem, and watch Qwen3-1.7B solve it, "
        "with or without the GRPO adapter. The answer is checked by the exact verifier. "
        "[Code](https://github.com/NafiyTP/signalgym) · [Model](https://huggingface.co/yifanbg/signalgym-qwen3-1.7b-grpo)"
    )
    state = gr.State(None)
    with gr.Row():
        task = gr.Dropdown(TASKS, value="aliasing", label="Task")
        level = gr.Slider(0, 4, value=2, step=1, label="Level (3 and 4 are harder)")
        gen = gr.Button("New problem")
    question = gr.Textbox(label="Problem", lines=5, interactive=False)
    with gr.Row():
        use_adapter = gr.Checkbox(value=True, label="Use the GRPO adapter (untick for the base model)")
        max_tokens = gr.Slider(256, 2048, value=1024, step=128, label="Max new tokens")
        run = gr.Button("Solve", variant="primary")
    answer = gr.Textbox(label="Model output", lines=14)
    verdict = gr.Markdown()
    gen.click(new_problem, [task, level], [question, state, answer, verdict])
    run.click(solve, [question, state, use_adapter, max_tokens], [answer, verdict])
    demo.load(new_problem, [task, level], [question, state, answer, verdict])

demo.queue(max_size=8).launch()
