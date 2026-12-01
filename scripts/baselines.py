"""Reward-hacking audit: how much reward do trivial strategies get?

* mode     : always answer the most frequent answer of a 2000-problem "training" set
* heuristic: a plausible shortcut a model could learn instead of the real computation

A good RLVR task keeps both close to 0.

    python scripts/baselines.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np

import signalgym as sg
from signalgym.answers import parse_list


def _series(p):
    return np.array(parse_list(p.question.split("x = ")[1].split("]")[0], p.metadata["N"]))


def heuristic(p) -> str:
    m, task = p.metadata, p.metadata["task"]
    if task == "aliasing":  # forget to fold: f mod fs
        fs = m["fs_eff"]
        if m["carrier"] is None:
            return str(m["f0"] % fs)
        return ", ".join(str(v) for v in sorted({(m["f0"] + m["carrier"]) % fs, abs(m["f0"] - m["carrier"]) % fs}))
    if task == "dominant_frequency":  # quarter of fs, peak sample value
        x = _series(p)
        return f"{m['fs'] // 4}, {np.max(np.abs(x - x.mean())):.1f}"
    if task == "iir_spectral_radius":  # largest |coefficient|
        return f"{np.max(np.abs(m['coefficients'])):.3f}"
    if task == "convolution":  # element-wise product / zeros
        return ", ".join(["0"] * len(p.answer.split(",")))
    if task == "ar_yule_walker":  # phi_k = rho(k), sigma2 = gamma(0)
        g = np.array(m["given"])
        phi = g[1 : m["order"] + 1] / g[0]
        vals = list(phi) + ([g[0]] if m["with_variance"] else [])
        return ", ".join(f"{v:.3f}" for v in vals)
    if task == "anomaly_index":  # most extreme value
        x = _series(p)
        return str(int(np.argmax(np.abs(x - np.median(x)))))
    raise KeyError(task)


def main() -> None:
    print(f"{'task':22s} {'lvl':>3s} {'mode':>7s} {'heur':>7s}")
    for name in sorted(sg.TASKS):
        for lvl in range(5):
            train = sg.create_dataset(name, 2000, seed=100, level=lvl)
            test = sg.create_dataset(name, 500, seed=200, level=lvl)
            mode = Counter(p.answer for p in train).most_common(1)[0][0]
            s_mode = np.mean([sg.score(f"<answer>{mode}</answer>", p) for p in test])
            s_heur = np.mean([sg.score(f"<answer>{heuristic(p)}</answer>", p) for p in test])
            print(f"{name:22s} {lvl:3d} {s_mode:7.3f} {s_heur:7.3f}")


if __name__ == "__main__":
    main()
