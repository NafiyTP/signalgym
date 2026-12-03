"""Build the results report (tables + figures) from the raw evaluation and training outputs.

Everything in results/ is regenerated from outputs/, so every number in the README
can be traced back to scored completions.

    python scripts/make_report.py                      # runs: every folder in outputs/grpo/
    python scripts/make_report.py --runs c-seed0 c-seed1 --out results

Inputs
  outputs/eval/<BASE>-nothink-<budget>/                       base model
  outputs/eval/<run>-checkpoint-<step>-nothink-<budget>/      GRPO checkpoints
  outputs/grpo/<run>/checkpoint-*/trainer_state.json          training logs
Outputs
  results/results.md, results/summary.json, results/fig_*.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_eval import load, paired_ci  # noqa: E402

import signalgym as sg  # noqa: E402
from signalgym.answers import parse_numbers  # noqa: E402
from signalgym.tasks.aliasing import fold  # noqa: E402
from signalgym.training import DEFAULT_TRAIN_CELLS, parse_cells  # noqa: E402

# validated categorical palette (dataviz reference palette, light surface)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEED_COLORS = ["#257de0", "#f47230", "#00b894"]
BASE_COLOR = "#9c9c9c"


# ----------------------------------------------------------------------------- data
def eval_dir(tag: str, budget: int) -> Path:
    return Path("outputs/eval") / f"{tag}-nothink-{budget}"


def checkpoints(run: str, budget: int) -> list[int]:
    steps = []
    for d in glob.glob(str(eval_dir(f"{run}-checkpoint-*", budget))):
        m = re.search(rf"{re.escape(run)}-checkpoint-(\d+)-nothink-{budget}$", d)
        if m and len(glob.glob(f"{d}/chunk_*.jsonl")) == 30:
            steps.append(int(m.group(1)))
    return sorted(steps)


def pooled(base, new, cells):
    """Paired pooled accuracy over the given cells (problems present in both)."""
    a, b = [], []
    for cell in cells:
        if cell in base and cell in new:
            common = sorted(set(base[cell]) & set(new[cell]))
            a += [base[cell][i] for i in common]
            b += [new[cell][i] for i in common]
    a, b = np.array(a), np.array(b)
    lo, hi = paired_ci(a, b)
    return {"base": a.mean(), "new": b.mean(), "delta": b.mean() - a.mean(), "lo": lo, "hi": hi, "n": len(a)}


def cell_acc(d: dict, cell, n_max: int = 30):
    v = [x for i, x in d.get(cell, {}).items() if i < n_max]
    return float(np.mean(v)) if v else float("nan")


def training_curve(run: str):
    ck = sorted(glob.glob(f"outputs/grpo/{run}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    if not ck or "smoke" in run:
        return None
    h = [x for x in json.load(open(ck[-1] + "/trainer_state.json"))["log_history"] if "reward" in x]
    if len(h) < 2:
        return None
    get = lambda k: np.array([float(x.get(k, np.nan)) for x in h])  # noqa: E731
    return {"step": get("step"), "reward": get("reward"),
            "length": get("completions/mean_length"), "clipped": get("completions/clipped_ratio")}


def aliasing_l4_outcomes(d: Path, n: int = 30) -> Counter:
    """correct / truncated / reasoning error, on the first n eval problems."""
    probs = {p.metadata["index"]: p for p in sg.create_dataset("aliasing", n, seed=10_000, level=4)}
    c: Counter = Counter()
    f = d / "chunk_aliasing_L4.jsonl"
    if not f.exists():
        return c
    for line in open(f):
        r = json.loads(line)
        if r["problem_index"] not in probs:
            continue
        if r["correct"] == 1:
            c["correct"] += 1
        elif r["finish_reason"] == "length":
            c["truncated"] += 1
        else:
            m = probs[r["problem_index"]].metadata
            hi, lo = m["f0"] + m["carrier"], abs(m["f0"] - m["carrier"])
            got = sorted(parse_numbers(r["extracted"]) or []) if r["extracted"] else []
            c["skipped decimation" if got == sorted({fold(hi, m["fs"]), fold(lo, m["fs"])}) else "other error"] += 1
    return c


# ----------------------------------------------------------------------------- plotting
def _style(ax, title, ylabel, xlabel="GRPO step"):
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_axisbelow(True)


def _label_ends(ax, items, min_gap_frac: float = 0.06):
    """Direct labels at line ends, nudged apart vertically so they never overlap.
    items: list of (x, y, text)."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    placed: list[float] = []
    for x, y, text in sorted(items, key=lambda t: t[1]):
        yy = max(y, placed[-1] + gap) if placed else y
        placed.append(yy)
        ax.annotate(text, (x, y), xytext=(x, yy), textcoords="data", va="center", fontsize=8,
                    color=INK, fontweight="bold", annotation_clip=False,
                    xycoords="data", horizontalalignment="left")


def fig_learning_curves(curves, base_vals, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    panels = [("train", "Trained levels, unseen problems", "pass@1"),
              ("ood", "Untrained harder levels (OOD)", "pass@1")]
    for ax, (key, title, yl) in zip(axes, panels):
        _style(ax, title, yl)
        xmax, ends = 0, []
        for i, (run, pts) in enumerate(curves.items()):
            xs = [0] + [p["step"] for p in pts]
            ys = [base_vals[key]] + [p[key]["new"] for p in pts]
            lo = [base_vals[key]] + [p[key]["new"] - (p[key]["delta"] - p[key]["lo"]) for p in pts]
            hi = [base_vals[key]] + [p[key]["new"] + (p[key]["hi"] - p[key]["delta"]) for p in pts]
            c = SEED_COLORS[i % len(SEED_COLORS)]
            ax.fill_between(xs, lo, hi, color=c, alpha=0.12, linewidth=0)
            ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=5, label=run,
                    markeredgecolor="white", markeredgewidth=1.5)
            ends.append((xs[-1], ys[-1], f"{run}  {ys[-1]:.2f}"))
            xmax = max(xmax, xs[-1])
        ax.axhline(base_vals[key], color=BASE_COLOR, linewidth=1.5, linestyle="--")
        ax.annotate(f"base {base_vals[key]:.2f}", (0, base_vals[key]), xytext=(4, 4), textcoords="offset points",
                    fontsize=8, color=INK2)
        ax.set_xlim(-10, xmax * 1.28)
        ax.set_ylim(0, 1 if key == "train" else max(0.4, ax.get_ylim()[1]))
        _label_ends(ax, [(x + xmax * 0.03, y, t) for x, y, t in ends])
    axes[0].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
    fig.text(0.01, 0.005, "Paired comparison on the same 30 eval problems per cell; shaded band = 95% bootstrap CI.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_aliasing_l4(series, budget_pts, base_val, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=150)
    _style(ax, "Composition on an unseen level: aliasing L4 (mixing + decimation)", "pass@1")
    ends = []
    for i, (run, pts) in enumerate(series.items()):
        c = SEED_COLORS[i % len(SEED_COLORS)]
        xs, ys = [0] + [p[0] for p in pts], [base_val] + [p[1] for p in pts]
        ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=5, markeredgecolor="white",
                markeredgewidth=1.5, label=f"{run}, 2048 tokens")
        if run in budget_pts:
            s, v = budget_pts[run]
            ax.plot([s], [v], marker="D", markersize=8, color="white", markeredgecolor=c, markeredgewidth=2,
                    linestyle="none", label=f"{run}, 4096 tokens")
            ends.append((s, v, f"{run} @4096: {v:.2f}"))
    ax.axhline(base_val, color=BASE_COLOR, linewidth=1.5, linestyle="--")
    ax.annotate(f"base {base_val:.2f}", (0, base_val), xytext=(4, 4), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_ylim(0, 1)
    xmax = max(p[0] for pts in series.values() for p in pts)
    ax.set_xlim(-10, xmax * 1.45)
    _label_ends(ax, [(x + xmax * 0.04, y, t) for x, y, t in ends])
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK2, ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_outcomes(rows, path):
    """Stacked horizontal bars: correct / reasoning error / truncated."""
    import matplotlib.pyplot as plt

    cats = [("correct", SEED_COLORS[0]), ("reasoning error", "#c2c2c2"), ("truncated", SEED_COLORS[1])]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(rows) + 1.2), dpi=150)
    for y, (label, c) in enumerate(reversed(rows)):
        n = sum(c.values()) or 1
        vals = {"correct": c["correct"] / n, "truncated": c["truncated"] / n}
        vals["reasoning error"] = 1 - vals["correct"] - vals["truncated"]
        left = 0.0
        for k, col in cats:
            w = vals[k]
            if w > 0:
                ax.barh(y, w - 0.004, left=left, color=col, height=0.62, edgecolor="white", linewidth=2)
                if w >= 0.08:
                    ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if k != "reasoning error" else INK)
            left += w
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    _style(ax, "aliasing L4 at a 2048-token budget: why answers fail", "", "share of completions")
    ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, col in cats]
    ax.legend(handles, [k for k, _ in cats], frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.28), labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_training(curves, path, window: int = 25):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=150)
    _style(axes[0], "Training reward", f"mean reward (rolling {window} steps)")
    _style(axes[1], "Completion length during training", f"mean tokens (rolling {window} steps)")
    ends: dict[str, list] = {"reward": [], "length": []}
    for i, (run, c) in enumerate(curves.items()):
        col = SEED_COLORS[i % len(SEED_COLORS)]
        w = max(1, min(window, len(c["step"]) // 4))  # few log points: smaller window
        k = np.ones(w) / w
        for ax, key in ((axes[0], "reward"), (axes[1], "length")):
            y = np.convolve(c[key], k, mode="valid")
            x = c["step"][w - 1:]
            ax.plot(x, y, color=col, linewidth=2, label=run)
            ends[key].append((x[-1], y[-1], run))
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, None)
    for ax, key in ((axes[0], "reward"), (axes[1], "length")):
        xmax = ax.get_xlim()[1]
        ax.set_xlim(0, xmax * 1.12)
        _label_ends(ax, [(x + xmax * 0.015, y, t) for x, y, t in ends[key]])
    axes[0].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--base", default="Qwen3-1.7B")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    runs = args.runs or sorted(os.path.basename(p) for p in glob.glob("outputs/grpo/*"))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    train_cells = parse_cells(DEFAULT_TRAIN_CELLS)
    base = load(eval_dir(args.base, 2048))
    all_cells = sorted(base)
    ood_cells = [c for c in all_cells if c not in set(train_cells)]
    md = ["# SignalGym results", "",
          f"Base model: `{args.base}` (non-thinking, 2048-token budget). Paired comparisons on the same "
          "eval problems (seed 10000, first 30 per cell, 4 samples each); 95% bootstrap CI over problems.", ""]
    summary: dict = {"runs": {}}

    # 1. learning curves (pooled train / OOD)
    curves, base_vals = {}, {}
    md += ["## Held-out accuracy over training", "",
           "| run | step | trained levels | OOD levels |", "|---|---:|---|---|"]
    for run in runs:
        pts = []
        for s in checkpoints(run, 2048):
            new = load(eval_dir(f"{run}-checkpoint-{s}", 2048))
            p = {"step": s, "train": pooled(base, new, train_cells), "ood": pooled(base, new, ood_cells)}
            base_vals = {"train": p["train"]["base"], "ood": p["ood"]["base"]}
            pts.append(p)
            md.append(f"| {run} | {s} | {p['train']['base']:.3f} -> **{p['train']['new']:.3f}** "
                      f"({p['train']['delta']:+.3f} [{p['train']['lo']:+.3f}, {p['train']['hi']:+.3f}]) "
                      f"| {p['ood']['base']:.3f} -> **{p['ood']['new']:.3f}** "
                      f"({p['ood']['delta']:+.3f} [{p['ood']['lo']:+.3f}, {p['ood']['hi']:+.3f}]) |")
        if pts:
            curves[run] = pts
            summary["runs"][run] = {"checkpoints": [
                {"step": p["step"], "train": {k: float(v) for k, v in p["train"].items()},
                 "ood": {k: float(v) for k, v in p["ood"].items()}} for p in pts]}
    md.append("")

    # 2. per-cell table at the last checkpoint common to all runs (2048 tokens)
    common = sorted(set.intersection(*[{p["step"] for p in v} for v in curves.values()])) if curves else []
    if common:
        s = common[-1]
        news = {run: load(eval_dir(f"{run}-checkpoint-{s}", 2048)) for run in curves}
        md += [f"## Per cell, checkpoint {s} (2048 tokens)", "",
               "| task | level | set | base | " + " | ".join(news) + " |",
               "|---|---:|---|---:|" + "---:|" * len(news)]
        for cell in all_cells:
            tag = "train" if cell in train_cells else "OOD"
            md.append(f"| {cell[0]} | {cell[1]} | {tag} | {cell_acc(base, cell):.2f} | "
                      + " | ".join(f"{cell_acc(n, cell):.2f}" for n in news.values()) + " |")
        md.append("")

    # 3. token budget sensitivity (cells evaluated at 4096)
    base4 = eval_dir(args.base, 4096)
    budget_pts = {}
    if base4.exists() and common:
        s = common[-1]
        b4 = load(base4)
        cells4 = sorted(b4)
        md += [f"## Token budget: 2048 vs 4096 (checkpoint {s})", "",
               "| task | level | model | 2048 | 4096 |", "|---|---:|---|---:|---:|"]
        for cell in cells4:
            md.append(f"| {cell[0]} | {cell[1]} | base | {cell_acc(base, cell):.2f} | {cell_acc(b4, cell):.2f} |")
            for run in curves:
                d4 = eval_dir(f"{run}-checkpoint-{s}", 4096)
                if d4.exists():
                    n2, n4 = load(eval_dir(f"{run}-checkpoint-{s}", 2048)), load(d4)
                    md.append(f"| {cell[0]} | {cell[1]} | {run} | {cell_acc(n2, cell):.2f} | {cell_acc(n4, cell):.2f} |")
                    if cell == ("aliasing", 4):
                        budget_pts[run] = (s, cell_acc(n4, cell))
        md.append("")

    # 4. aliasing L4 failure analysis (2048 tokens)
    diag_rows = [("base", aliasing_l4_outcomes(eval_dir(args.base, 2048)))]
    for run, pts in curves.items():
        for p in pts:
            if p["step"] % 200 == 0:
                diag_rows.append((f"{run} @ {p['step']}", aliasing_l4_outcomes(eval_dir(f"{run}-checkpoint-{p['step']}", 2048))))
    diag_rows = [r for r in diag_rows if sum(r[1].values())]
    if diag_rows:
        md += ["## aliasing L4 at 2048 tokens: outcome of each completion", "",
               "| model | n | correct | truncated | skipped decimation | other error |", "|---|---:|---:|---:|---:|---:|"]
        for label, c in diag_rows:
            n = sum(c.values())
            md.append(f"| {label} | {n} | " + " | ".join(f"{c[k] / n:.0%}" for k in
                      ("correct", "truncated", "skipped decimation", "other error")) + " |")
        md.append("")

    # 5. training logs
    tcurves = {run: c for run in runs if (c := training_curve(run)) is not None}
    if tcurves:
        md += ["## Training logs (mean per block of 50 steps)", "",
               "| run | steps | reward | mean length | truncated |", "|---|---|---:|---:|---:|"]
        for run, c in tcurves.items():
            for i in range(0, len(c["step"]), 50):
                sl = slice(i, i + 50)
                md.append(f"| {run} | {int(c['step'][sl][0])}-{int(c['step'][sl][-1])} | {np.nanmean(c['reward'][sl]):.2f} "
                          f"| {np.nanmean(c['length'][sl]):.0f} | {np.nanmean(c['clipped'][sl]):.3f} |")
        md.append("")

    figs = []
    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        if curves:
            fig_learning_curves(curves, base_vals, out / "fig_learning_curves.png"); figs.append("fig_learning_curves.png")
            series = {run: [(p["step"], cell_acc(load(eval_dir(f"{run}-checkpoint-{p['step']}", 2048)), ("aliasing", 4)))
                            for p in pts] for run, pts in curves.items()}
            fig_aliasing_l4(series, budget_pts, cell_acc(base, ("aliasing", 4)), out / "fig_aliasing_l4.png")
            figs.append("fig_aliasing_l4.png")
        if diag_rows:
            fig_outcomes(diag_rows, out / "fig_aliasing_l4_outcomes.png"); figs.append("fig_aliasing_l4_outcomes.png")
        if tcurves:
            fig_training(tcurves, out / "fig_training.png"); figs.append("fig_training.png")
        md = md[:4] + [f"![{f}]({f})" for f in figs] + [""] + md[4:]

    (out / "results.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}/results.md, {out}/summary.json" + (", " + ", ".join(figs) if figs else ""))


if __name__ == "__main__":
    main()
