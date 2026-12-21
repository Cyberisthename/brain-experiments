"""Summarize mega_extra runs and the public connectome catalog."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROWS = [json.loads(l) for l in (HERE / "out_mega" / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
SUMMARY = json.loads((HERE / "out_mega" / "summary.json").read_text(encoding="utf-8"))
ARMS = ["FRANKEN_FIXED", "MEGA_FIXED", "ER_MEGA"]
TASKS = ["MC", "NARMA", "PC_HARD"]
HIGHER = {"MC", "PC_HARD"}


def scores(arm, task):
    return np.array([r["score"] for r in ROWS if r["arm"] == arm and r["task"] == task], dtype=float)


def main() -> None:
    lines = [
        "# Mega Frankenstein with extra public pieces",
        "",
        "Base graft: FlyWire CX + MICrONS mouse + H01 human.",
        "Added: herm/male/dauer worm, finch Area X, MaleCNS CX, Ciona, Platynereis SM, mouse retina.",
        "Fixed delays 1..5. Ridge alpha tuned per arm/task on seeds 90-92. Eval seeds 0-7.",
        "",
        "## Module sizes",
        "",
    ]
    for k, v in SUMMARY["sizes"].items():
        lines.append(f"- `{k}`: {v}")
    lines.append(f"- MEGA total: {sum(SUMMARY['sizes'].values())}")
    lines += ["", "## Means", "", "| Arm | MC ↑ | NARMA ↓ | PC_HARD ↑ |", "|---|---:|---:|---:|"]
    for arm in ARMS:
        vals = []
        for task in TASKS:
            s = scores(arm, task)
            vals.append(f"{s.mean():.4f}±{s.std(ddof=1):.4f}")
        lines.append(f"| `{arm}` | " + " | ".join(vals) + " |")
    lines += ["", "## Paired comparisons", ""]
    for a, b, label in (
        ("MEGA_FIXED", "ER_MEGA", "MEGA vs random twin"),
        ("MEGA_FIXED", "FRANKEN_FIXED", "MEGA vs base Frankenstein"),
    ):
        for task in TASKS:
            x, y = scores(a, task), scores(b, task)
            alt = "greater" if task in HIGHER else "less"
            p = float(wilcoxon(x, y, alternative=alt).pvalue)
            lines.append(f"- {label}, {task}: mean delta {(x - y).mean():+.4f}, p={p:.4g}.")
    lines += [
        "",
        "## Catalog notes",
        "",
        "- Added from public no-login downloads: herm/male/dauer worm, finch Area X, MaleCNS CX,",
        "  Ciona tadpole CNS, Platynereis sensory–motor, mouse retina IPL.",
        "- Still blocked or unusable: Fish1 (CAVE login), octopus neuron edge list (viewer only),",
        "  Fire&Wire zebrafish draft, full Platynereis body (R tbl_graph only).",
        "",
    ]
    (HERE / "RESULTS_mega_extra.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
