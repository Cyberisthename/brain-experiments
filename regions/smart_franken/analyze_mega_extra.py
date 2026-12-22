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
        "Added: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB, FlyWire female MB, Ciona, Platynereis full, mouse retina, Fish1 rhombomere 3, macaque S1.",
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
    er_mc = scores("ER_MEGA", "MC")
    er_narma = scores("ER_MEGA", "NARMA")
    lines += [
        "",
        "The random twin was unstable on this run. ER MC seeds ranged from "
        f"{er_mc.min():.3f} to {er_mc.max():.3f}, and "
        f"{int((er_narma > 1).sum())} ER NARMA seeds were above 1. "
        "MEGA itself stayed in a tight band. This is still a reservoir check, "
        "not a claim that the animal wiring is a brain.",
        "",
        "## Catalog notes",
        "",
        "- Added from public downloads: herm/male/dauer/L1 worm, finch Area X, MaleCNS CX+MB,",
        "  FlyWire female MB (KC/MBON/DAN/ALPN), Ciona tadpole CNS, Platynereis whole-body, mouse retina IPL,",
        "  Fish1 rhombomere 3, and the Loomba macaque L2/3 S1 patch.",
        "- FlyWire CAVE login confirmed `flywire_fafb_public` v783; wiring still from the public Shiu dump.",
        "- Dolphin MRI is on the live map only. No dolphin synapse list was found.",
        "- The same MEGA graft is exported for the VEX AIR drone course in `demos/franken-pilot/`.",
        "- MICrONS CAVE (`minnie65_public`) still needs its terms of service accepted.",
        "- Still unusable: octopus (viewer only), Fire&Wire (restricted).",
        "",
    ]
    (HERE / "RESULTS_mega_extra.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
