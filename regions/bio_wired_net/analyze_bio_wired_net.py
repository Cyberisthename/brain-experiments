#!/usr/bin/env python3
"""Analyze bio_wired_net runs; write RESULTS.md + figs/bio_wired_net.png."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIGS = HERE / "figs"
FIGS.mkdir(exist_ok=True)

ARMS = ["EI_SBM", "DEPTH", "BOTH", "RAND_MATCH", "DENSE"]
PRIMARY = [("XOR", "greater"), ("CHAR", "less")]  # bio > RAND on XOR acc; bio < RAND on CHAR loss
ALPHA = 0.05
N_PRIMARY = 6  # 3 bio arms x 2 tasks

def load_runs():
    rows = []
    p = OUT / "runs.jsonl"
    if not p.exists():
        raise SystemExit("missing out/runs.jsonl")
    for line in p.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def paired_wilcoxon_p(a, b, alternative="greater"):
    """Paired Wilcoxon signed-rank on matched seeds (prereg). Fallback: sign test."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    try:
        from scipy.stats import wilcoxon
        # scipy>=1.9 supports alternative=; older may not
        try:
            return float(wilcoxon(a, b, alternative=alternative, zero_method="wilcox").pvalue)
        except TypeError:
            # two-sided only; convert roughly for reporting
            p2 = float(wilcoxon(a, b, zero_method="wilcox").pvalue)
            diff = a - b
            if alternative == "greater":
                return p2 / 2 if diff.mean() > 0 else 1 - p2 / 2
            if alternative == "less":
                return p2 / 2 if diff.mean() < 0 else 1 - p2 / 2
            return p2
    except Exception:
        diff = a - b
        nz = diff[diff != 0]
        if len(nz) == 0:
            return 1.0
        # sign test
        from math import comb
        k = int((nz > 0).sum()) if alternative != "less" else int((nz < 0).sum())
        if alternative == "two-sided":
            k = max(k, len(nz) - k)
            # one-sided tail then *2
            p = sum(comb(len(nz), i) for i in range(k, len(nz) + 1)) / (2 ** len(nz))
            return min(1.0, 2 * p)
        p = sum(comb(len(nz), i) for i in range(k, len(nz) + 1)) / (2 ** len(nz))
        return float(p)

def main():
    rows = load_runs()
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["task"]), []).append(r)

    lines = []
    lines.append("# RESULTS — bio_wired_net\n")
    lines.append("Prereg: `PREREG_bio_wired_net.md` (frozen 2026-10-29 08:31:39 EDT).\n")
    lines.append("Primary (Bonferroni α=0.05/6): each of EI_SBM, DEPTH, BOTH vs RAND_MATCH on XOR (higher better) and CHAR (lower better). Seeds 1100–1111.\n")

    # summary table
    lines.append("\n## Summary (mean ± sd over seeds)\n")
    lines.append("| arm | XOR acc ↑ | CHAR CE ↓ | NARMA NRMSE ↓ | n_params |\n|---|---|---|---|---|")
    table = {}
    for arm in ARMS:
        def stats(task):
            xs = [r["metric"] for r in by.get((arm, task), [])]
            if not xs:
                return float("nan"), float("nan"), []
            return float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, xs
        xm, xs, xv = stats("XOR")
        cm, cs, cv = stats("CHAR")
        nm, ns, nv = stats("NARMA")
        npar = by.get((arm, "XOR"), [{}])[0].get("n_params", "?")
        lines.append(f"| {arm} | {xm:.3f}±{xs:.3f} | {cm:.3f}±{cs:.3f} | {nm:.3f}±{ns:.3f} | {npar} |")
        table[arm] = dict(XOR=(xm, xs, xv), CHAR=(cm, cs, cv), NARMA=(nm, ns, nv))

    lines.append("\n## Primary tests vs RAND_MATCH (paired Wilcoxon, Bonferroni)\n")
    lines.append("| comparison | task | direction | p raw | p adj | pass? |\n|---|---|---|---|---|---|")
    # seed-aligned vectors for paired tests
    def seed_metric(arm, task):
        rs = by.get((arm, task), [])
        return {r["seed"]: r["metric"] for r in rs}

    verdicts = []
    wins = {}
    for arm in ("EI_SBM", "DEPTH", "BOTH"):
        arm_ok = True
        for task, alt in PRIMARY:
            sa, sb = seed_metric(arm, task), seed_metric("RAND_MATCH", task)
            seeds = sorted(set(sa) & set(sb))
            a = [sa[s] for s in seeds]
            b = [sb[s] for s in seeds]
            if len(a) < 3:
                p = 1.0
            else:
                p = paired_wilcoxon_p(a, b, alternative=alt)
            padj = min(1.0, p * N_PRIMARY)
            ok = padj < ALPHA
            verdicts.append(ok)
            if not ok:
                arm_ok = False
            lines.append(f"| {arm} vs RAND_MATCH | {task} | {alt} | {p:.4g} | {padj:.4g} | {'YES' if ok else 'no'} |")
        wins[arm] = arm_ok

    n_pass = sum(verdicts)
    win_arms = [a for a, ok in wins.items() if ok]
    if win_arms:
        verd = f"SUPPORTED for {', '.join(win_arms)} (beats RAND_MATCH on BOTH XOR and CHAR after Bonferroni)."
    else:
        verd = "NOT SUPPORTED — no bio arm beats RAND_MATCH on both primary endpoints after Bonferroni."
    lines.append(f"\n**Primary verdict:** {verd} ({n_pass}/{len(verdicts)} comparisons significant).\n")

    lines.append("\n## Learning curves\nSee `figs/bio_wired_net.png` (mean metric vs epoch ± SEM).\n")
    lines.append("\n## Honesty notes\n")
    lines.append("- Hyperparams tuned on seeds 90–92 only (EI_SBM + RAND_MATCH, XOR+CHAR).\n")
    lines.append("- Eval seeds 1100–1111 held out.\n")
    lines.append("- Dense arm uses smaller N so parameter count ≈ sparse nnz + Win + readout.\n")
    lines.append("- CPU PyTorch BPTT; ≤2 workers; engine2 concurrent.\n")

    (HERE / "RESULTS_bio_wired_net.md").write_text("\n".join(lines) + "\n")
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("wrote RESULTS_bio_wired_net.md")

    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("no matplotlib", e)
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    colors = dict(EI_SBM="#1b9e77", DEPTH="#d95f02", BOTH="#7570b3", RAND_MATCH="#e7298a", DENSE="#666666")
    for ax, task, ylabel, better in zip(
        axes, ["XOR", "CHAR", "NARMA"],
        ["XOR accuracy ↑", "CHAR CE ↓", "NARMA NRMSE ↓"],
        ["higher", "lower", "lower"],
    ):
        for arm in ARMS:
            rs = by.get((arm, task), [])
            if not rs:
                continue
            curves = [r.get("curve") or [] for r in rs]
            if not curves or not curves[0]:
                continue
            T = min(len(c) for c in curves)
            M = np.array([[c[t]["metric"] for t in range(T)] for c in curves], float)
            mean = M.mean(0); sem = M.std(0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else np.zeros(T)
            ep = np.arange(T)
            ax.plot(ep, mean, color=colors[arm], label=arm, lw=1.8)
            ax.fill_between(ep, mean - sem, mean + sem, color=colors[arm], alpha=0.15)
        ax.set_title(task)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("bio_wired_net learning curves (seeds 1100–1111)", fontsize=11)
    fig.tight_layout()
    outp = FIGS / "bio_wired_net.png"
    fig.savefig(outp, dpi=140)
    print("wrote", outp)

if __name__ == "__main__":
    main()
