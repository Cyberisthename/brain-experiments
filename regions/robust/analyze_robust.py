"""Analyze robust suite jsonl → tables + RESULTS sections."""
from __future__ import annotations
import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import mannwhitneyu

OUT = Path(__file__).resolve().parent / "out"
ARMS = ["FLY_CX", "FRANKEN", "ER", "SHUF", "DENS_MATCHED"]
CONTROLS = ["ER", "SHUF", "DENS_MATCHED", "FLY_CX"]
LESION_FRACS = [0.05, 0.10, 0.20, 0.40]


def load(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.open():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "error" in r:
            continue
        rows.append(r)
    return rows


def mw(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def mean_sd(xs):
    xs = np.asarray(xs, float); xs = xs[np.isfinite(xs)]
    if len(xs) == 0:
        return float("nan"), float("nan"), 0
    return float(xs.mean()), float(xs.std(ddof=1) if len(xs) > 1 else 0.0), len(xs)


def analyze_lesion(rows):
    # retention by arm, seed, task, mode, frac
    by = defaultdict(list)
    intact = {}
    for r in rows:
        if r.get("test") != "lesion":
            continue
        key = (r["arm"], r["seed"], r["task"])
        if r["mode"] == "intact":
            intact[key] = r["value"]
            continue
        by[(r["arm"], r["task"], r["mode"], r["frac"])].append(r["retention"])

    summaries = defaultdict(dict)  # arm -> metric -> list of per-seed
    # per-seed mean retention over fracs
    per_seed = defaultdict(list)  # (arm,task,mode,seed) -> retentions
    at40 = defaultdict(list)
    for r in rows:
        if r.get("test") != "lesion" or r["mode"] == "intact":
            continue
        per_seed[(r["arm"], r["task"], r["mode"], r["seed"])].append(r["retention"])
        if abs(r["frac"] - 0.40) < 1e-9:
            at40[(r["arm"], r["task"], r["mode"])].append(r["retention"])

    mean_ret = defaultdict(list)
    for (arm, task, mode, seed), vals in per_seed.items():
        m = float(np.nanmean(vals))
        mean_ret[(arm, task, mode)].append(m)

    report = {"by_frac": {}, "mean_ret": {}, "at40": {}, "contrasts": []}
    for arm in ARMS:
        for task in ("MC", "NARMA"):
            for mode in ("random", "hub"):
                m, s, n = mean_sd(mean_ret[(arm, task, mode)])
                report["mean_ret"][f"{arm}|{task}|{mode}"] = dict(mean=m, sd=s, n=n)
                m4, s4, n4 = mean_sd(at40[(arm, task, mode)])
                report["at40"][f"{arm}|{task}|{mode}"] = dict(mean=m4, sd=s4, n=n4)
                for frac in LESION_FRACS:
                    m, s, n = mean_sd(by[(arm, task, mode, frac)])
                    report["by_frac"][f"{arm}|{task}|{mode}|{frac}"] = dict(mean=m, sd=s, n=n)

    # planned contrasts
    planned = []
    for task in ("MC", "NARMA"):
        for mode in ("random", "hub"):
            planned.append(("mean_ret", task, mode, mean_ret))
            planned.append(("at40", task, mode, {k: v for k, v in at40.items()}))

    contrasts = []
    for kind, task, mode, store in [
        ("mean_ret", "MC", "random", mean_ret),
        ("mean_ret", "MC", "hub", mean_ret),
        ("mean_ret", "NARMA", "random", mean_ret),
        ("mean_ret", "NARMA", "hub", mean_ret),
        ("at40", "MC", "random", at40),
        ("at40", "MC", "hub", at40),
        ("at40", "NARMA", "random", at40),
        ("at40", "NARMA", "hub", at40),
    ]:
        fvals = store[("FRANKEN", task, mode)] if kind == "mean_ret" else store[("FRANKEN", task, mode)]
        # fix: mean_ret keys are (arm,task,mode); at40 same
        fvals = store[("FRANKEN", task, mode)]
        for ctrl in CONTROLS:
            cvals = store[(ctrl, task, mode)]
            p = mw(fvals, cvals)
            fm, fs, fn = mean_sd(fvals); cm, cs, cn = mean_sd(cvals)
            contrasts.append(dict(
                metric=f"{kind}_{task}_{mode}",
                franken=fm, control=ctrl, ctrl_mean=cm,
                delta=fm - cm, p=p, n_f=fn, n_c=cn,
            ))
    report["contrasts"] = contrasts
    return report


def analyze_noise(rows):
    auc = defaultdict(list)
    by = defaultdict(list)
    for r in rows:
        if r.get("test") == "noise_auc":
            auc[(r["arm"], r["task"], r["channel"])].append(r["auc"])
        elif r.get("test") == "noise":
            by[(r["arm"], r["task"], r["channel"], r["sigma"])].append(r["retention"])
    report = {"auc": {}, "by_sigma": {}, "contrasts": []}
    for arm in ARMS:
        for task in ("MC", "NARMA"):
            for ch in ("input", "state"):
                m, s, n = mean_sd(auc[(arm, task, ch)])
                report["auc"][f"{arm}|{task}|{ch}"] = dict(mean=m, sd=s, n=n)
    contrasts = []
    for task in ("MC", "NARMA"):
        for ch in ("input", "state"):
            fvals = auc[("FRANKEN", task, ch)]
            for ctrl in CONTROLS:
                cvals = auc[(ctrl, task, ch)]
                p = mw(fvals, cvals)
                fm, _, _ = mean_sd(fvals); cm, _, _ = mean_sd(cvals)
                contrasts.append(dict(metric=f"auc_{task}_{ch}", franken=fm,
                                      control=ctrl, ctrl_mean=cm, delta=fm - cm, p=p))
    report["contrasts"] = contrasts
    return report


def analyze_fewshot(rows):
    at = defaultdict(list)
    n90s = defaultdict(list)
    for r in rows:
        if r.get("test") == "fewshot":
            at[(r["arm"], r["task"], r["n_train"])].append(r["value"])
        elif r.get("test") == "fewshot_n90":
            n90s[(r["arm"], r["task"])].append(r["n90"])
    report = {"at": {}, "n90": {}, "contrasts": []}
    for arm in ARMS:
        for task in ("MC", "NARMA"):
            for nt in [50, 100, 200, 500, 1500]:
                m, s, n = mean_sd(at[(arm, task, nt)])
                report["at"][f"{arm}|{task}|{nt}"] = dict(mean=m, sd=s, n=n)
            m, s, n = mean_sd(n90s[(arm, task)])
            report["n90"][f"{arm}|{task}"] = dict(mean=m, sd=s, n=n)
    contrasts = []
    for task in ("MC", "NARMA"):
        fvals = at[("FRANKEN", task, 100)]
        for ctrl in CONTROLS:
            cvals = at[(ctrl, task, 100)]
            # for NARMA lower is better — still report raw MW two-sided
            p = mw(fvals, cvals)
            fm, _, _ = mean_sd(fvals); cm, _, _ = mean_sd(cvals)
            contrasts.append(dict(metric=f"n100_{task}", franken=fm, control=ctrl,
                                  ctrl_mean=cm, delta=fm - cm, p=p))
    fvals = n90s[("FRANKEN", "MC")]
    for ctrl in CONTROLS:
        cvals = n90s[(ctrl, "MC")]
        p = mw(fvals, cvals)
        fm, _, _ = mean_sd(fvals); cm, _, _ = mean_sd(cvals)
        contrasts.append(dict(metric="n90_MC", franken=fm, control=ctrl,
                              ctrl_mean=cm, delta=fm - cm, p=p))
    report["contrasts"] = contrasts
    return report


def analyze_hyper(rows):
    frac = defaultdict(list)
    for r in rows:
        if r.get("test") == "hyper_frac":
            frac[(r["arm"], r["task"])].append(r["frac_within_90"])
    report = {"frac": {}, "contrasts": []}
    for arm in ARMS:
        for task in ("MC", "NARMA"):
            m, s, n = mean_sd(frac[(arm, task)])
            report["frac"][f"{arm}|{task}"] = dict(mean=m, sd=s, n=n)
    contrasts = []
    for task in ("MC", "NARMA"):
        fvals = frac[("FRANKEN", task)]
        for ctrl in CONTROLS:
            cvals = frac[(ctrl, task)]
            p = mw(fvals, cvals)
            fm, _, _ = mean_sd(fvals); cm, _, _ = mean_sd(cvals)
            contrasts.append(dict(metric=f"hyper_frac_{task}", franken=fm,
                                  control=ctrl, ctrl_mean=cm, delta=fm - cm, p=p))
    report["contrasts"] = contrasts
    return report


def bonferroni(contrasts, extra=0):
    m = len(contrasts) + extra
    for c in contrasts:
        p = c.get("p")
        c["p_bonf"] = min(1.0, p * m) if p == p else float("nan")
        c["sig"] = bool(c["p_bonf"] < 0.05) if c["p_bonf"] == c["p_bonf"] else False
    return contrasts, m


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{x:.{nd}f}"


def write_results_lesion(rep, n_family):
    lines = []
    lines.append("# Robustness results\n")
    lines.append("Prereg: `PREREGISTRATION_robust.md`. Written as tests finish.\n")
    lines.append("## (1) Lesion\n")
    lines.append("Retention = MC_les/MC_intact (↑) or NARMA_intact/NARMA_les clipped (↑).\n")
    lines.append("### Mean retention across 5/10/20/40% (8 seeds)\n")
    lines.append("| arm | MC random | MC hub | NARMA random | NARMA hub |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        cells = []
        for task, mode in [("MC","random"),("MC","hub"),("NARMA","random"),("NARMA","hub")]:
            d = rep["mean_ret"][f"{arm}|{task}|{mode}"]
            cells.append(f"{fmt(d['mean'])} ± {fmt(d['sd'])}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("\n### Retention at 40% lesion\n")
    lines.append("| arm | MC random | MC hub | NARMA random | NARMA hub |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        cells = []
        for task, mode in [("MC","random"),("MC","hub"),("NARMA","random"),("NARMA","hub")]:
            d = rep["at40"][f"{arm}|{task}|{mode}"]
            cells.append(f"{fmt(d['mean'])} ± {fmt(d['sd'])}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("\n### Retention by fraction (MC, random)\n")
    lines.append("| arm | 5% | 10% | 20% | 40% |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        cells = [fmt(rep["by_frac"][f"{arm}|MC|random|{f}"]["mean"]) for f in LESION_FRACS]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("\n### Retention by fraction (MC, hub)\n")
    lines.append("| arm | 5% | 10% | 20% | 40% |")
    lines.append("|---|---:|---:|---:|---:|")
    for arm in ARMS:
        cells = [fmt(rep["by_frac"][f"{arm}|MC|hub|{f}"]["mean"]) for f in LESION_FRACS]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    cons, m = bonferroni(rep["contrasts"], extra=0)
    # note: full family size applied later when all tests done; for partial use lesion-only m
    lines.append(f"\n### FRANKEN vs controls (lesion-only Bonferroni m={m})\n")
    lines.append("| metric | FRANKEN | control | ctrl mean | Δ | p | p_bonf | sig |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---|")
    for c in cons:
        lines.append(
            f"| {c['metric']} | {fmt(c['franken'])} | {c['control']} | {fmt(c['ctrl_mean'])} | "
            f"{fmt(c['delta'])} | {fmt(c['p'],4)} | {fmt(c['p_bonf'],4)} | "
            f"{'YES' if c['sig'] else 'no'} |"
        )
    # plain verdict
    wins = [c for c in cons if c["sig"] and c["delta"] > 0]
    losses = [c for c in cons if c["sig"] and c["delta"] < 0]
    lines.append("\n### Plain verdict — lesion\n")
    if not wins and not losses:
        lines.append(
            "No FRANKEN-vs-control lesion contrast survives Bonferroni on the lesion family. "
            "Directionally check the means above; do not claim a win yet.\n"
        )
    else:
        if wins:
            lines.append("Surviving FRANKEN **wins** (higher retention): " +
                         ", ".join(f"{c['metric']} vs {c['control']}" for c in wins) + ".\n")
        if losses:
            lines.append("Surviving FRANKEN **losses** (lower retention): " +
                         ", ".join(f"{c['metric']} vs {c['control']}" for c in losses) + ".\n")
    # intact scores for context
    lines.append("\n### Intact baselines (for context)\n")
    lines.append("_See raw lesion.jsonl intact rows; frankenstein-scale MC expected ~5–8._\n")
    lines.append("\n## (2) Noise — pending\n")
    lines.append("## (3) Few-shot — pending\n")
    lines.append("## (4) Hyperparameter grid — pending\n")
    return "\n".join(lines), cons


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "lesion"
    if which == "lesion":
        rows = load(OUT / "lesion.jsonl")
        rep = analyze_lesion(rows)
        text, cons = write_results_lesion(rep, len(rep["contrasts"]))
        (OUT.parent / "RESULTS_robust.md").write_text(text)
        (OUT / "analyze_lesion.json").write_text(json.dumps(rep, indent=2, default=float))
        print(text)
        print("wrote RESULTS_robust.md", "contrasts", len(cons))
