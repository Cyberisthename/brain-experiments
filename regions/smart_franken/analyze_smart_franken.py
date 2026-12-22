"""Summarize smart_franken runs into RESULTS_smart_franken.md."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROWS = [json.loads(line) for line in (HERE / "out" / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
SUMMARY = json.loads((HERE / "out" / "summary.json").read_text(encoding="utf-8"))

ARMS = ["FLY_CX_FIXED", "FRANKEN_FIXED", "ER_FIXED"]
TASKS = ["MC", "NARMA", "PC_HARD"]
HIGHER = {"MC", "PC_HARD"}


def scores(arm, task):
    return np.array([r["score"] for r in ROWS if r["arm"] == arm and r["task"] == task], dtype=float)


def main() -> None:
    lines = [
        "# Smart Frankenstein results",
        "",
        "FlyWire CX + MICrONS mouse + H01 human, fixed delays 1..5, leak 0.2, bridge sigma 0.05.",
        "Ridge alpha tuned per arm and task on seeds 90-92. Eval seeds 0-7.",
        "ER_FIXED is the same size, density, signs, delays, and bridge recipe with random block wiring.",
        "",
        "This is a reservoir score, not animal behavior. Earlier runs in this repo already found that",
        "matched random wiring often beats the real graft on these generic tasks.",
        "",
        "## Means",
        "",
        "| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |",
        "|---|---:|---:|---:|",
    ]
    means = {}
    for arm in ARMS:
        vals = []
        for task in TASKS:
            s = scores(arm, task)
            means[(arm, task)] = float(s.mean())
            vals.append(f"{s.mean():.4f}±{s.std(ddof=1):.4f}")
        lines.append(f"| `{arm}` | " + " | ".join(vals) + " |")
    lines += ["", "## Paired comparisons, seeds 0-7", ""]
    lines.append("One-sided Wilcoxon. With n=8, p=0.0039 means every seed went the same way.")
    lines.append("")
    for other, label in (("ER_FIXED", "random twin"), ("FLY_CX_FIXED", "fly CX")):
        for task in TASKS:
            frank = scores("FRANKEN_FIXED", task)
            base = scores(other, task)
            alt = "greater" if task in HIGHER else "less"
            p = float(wilcoxon(frank, base, alternative=alt).pvalue)
            delta = float((frank - base).mean())
            lines.append(f"- FRANKEN vs {label}, {task}: mean delta {delta:+.4f}, p={p:.4g}.")
    lines += ["", "## Tuned alpha", ""]
    for key, alpha in SUMMARY["chosen_alpha"].items():
        lines.append(f"- `{key}`: {alpha}")
    lines += [
        "",
        "## What was left out",
        "",
        "- Chatbot / quantum repos: those projects are classical simulations and do not add a connectome.",
        "- Fish1, octopus, and male CNS: no usable public edge list was loaded for this graft.",
        "- Real myelin delays: extractor is absent here, and the earlier graft did not inherit the human-patch myelin win.",
        "- C. elegans and zebra finch: mega-Frankenstein already found that adding them did not beat size-matched controls.",
        "",
    ]
    (HERE / "RESULTS_smart_franken.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
