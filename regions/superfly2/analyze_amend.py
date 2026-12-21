"""Analyze amendment eval (or smoke) against the frozen PREREG_AMEND contrasts."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

H = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT_DIR", os.path.join(H, "out_amend"))
smoke = os.environ.get("SMOKE") == "1" or (len(sys.argv) > 1 and sys.argv[1] == "smoke")
src = os.path.join(OUT, "smoke.jsonl" if smoke else "eval.jsonl")
ORDER = [
    "SUPERFLY2_MALE",
    "SUPERFLY2_MALE_RANDWIRE",
    "SUPERFLY3_RULES",
    "SUPERFLY3_RULES_RANDWIRE",
    "EMPN+SCNC+ALL3+TR",
    "RANDMOD",
    "FLY",
]
PUB = {"EMPN+SCNC+ALL3+TR": 0.637, "RANDMOD": 0.700, "FLY": 0.562}
FAMILIES = {
    "A_male_swap": [
        ("SUPERFLY2_MALE", "EMPN+SCNC+ALL3+TR", "Better super fly"),
        ("SUPERFLY2_MALE", "RANDMOD", "New best fly in the maze"),
        ("SUPERFLY2_MALE", "SUPERFLY2_MALE_RANDWIRE", "Male wiring matters"),
    ],
    "B_rules": [
        ("SUPERFLY3_RULES", "SUPERFLY2_MALE", "Rules improve the male swap"),
        ("SUPERFLY3_RULES", "RANDMOD", "Rules yield a new best fly"),
        ("SUPERFLY3_RULES", "SUPERFLY3_RULES_RANDWIRE", "Rules-modified wiring matters"),
    ],
}


def contrast_rows(P, pairs, bonf):
    C = []
    for a, b, name in pairs:
        if a not in P.columns or b not in P.columns:
            C.append(dict(family="", contrast=f"{a} vs {b}", criterion=name, n=0,
                          mean_a=np.nan, mean_b=np.nan, delta=np.nan,
                          seeds_a_better=0, seeds_tied=0, seeds_b_better=0,
                          p_wilcoxon=np.nan, p_bonf=np.nan, p_mw=np.nan, p_mw_bonf=np.nan, sig=False))
            continue
        x, y = P[a], P[b]
        both = x.notna() & y.notna()
        x, y = x[both], y[both]
        d = x - y
        n = int(both.sum())
        if n >= 2 and (d != 0).any():
            try:
                pw = float(wilcoxon(x, y, alternative="two-sided").pvalue)
            except ValueError:
                pw = 1.0
        else:
            pw = 1.0 if n >= 1 else float("nan")
        if n >= 2:
            pm = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
        else:
            pm = float("nan")
        p_bonf = min(1.0, bonf * pw) if pw == pw else float("nan")
        p_mw_bonf = min(1.0, bonf * pm) if pm == pm else float("nan")
        C.append(dict(family="", contrast=f"{a} vs {b}", criterion=name, n=n,
                      mean_a=float(x.mean()) if n else float("nan"),
                      mean_b=float(y.mean()) if n else float("nan"),
                      delta=float(d.mean()) if n else float("nan"),
                      seeds_a_better=int((d > 0).sum()), seeds_tied=int((d == 0).sum()),
                      seeds_b_better=int((d < 0).sum()),
                      p_wilcoxon=pw, p_bonf=p_bonf, p_mw=pm, p_mw_bonf=p_mw_bonf,
                      sig=bool(p_bonf < 0.05) if p_bonf == p_bonf else False))
    return C


def main():
    if not os.path.exists(src):
        raise SystemExit(f"missing {src}")
    D = pd.read_json(src, lines=True)
    rows = []
    for a in ORDER:
        x = D[D.arm == a]
        rows.append(dict(
            arm=a, n=len(x),
            success=float(x.success.mean()) if len(x) else float("nan"),
            sd=float(x.success.std(ddof=1)) if len(x) > 1 else float("nan"),
            train_food=float(x.train_food_rate.mean()) if len(x) and "train_food_rate" in x else float("nan"),
            threat_loom=float(x.threat_hit_loom.mean()) if len(x) and "threat_hit_loom" in x else float("nan"),
            steps=float(x.steps_to_food.mean()) if len(x) and "steps_to_food" in x else float("nan"),
            wq=float(x.wq_final.mean()) if len(x) and "wq_final" in x else float("nan"),
            sec=float(x.sec.mean()) if len(x) else float("nan"),
            v2b_published=PUB.get(a, np.nan),
        ))
    T = pd.DataFrame(rows)
    P = D.pivot_table(index="seed", columns="arm", values="success") if len(D) else pd.DataFrame()
    allC = []
    for fam, pairs in FAMILIES.items():
        part = contrast_rows(P, pairs, 3)
        for r in part:
            r["family"] = fam
        allC.extend(part)
    # uncorrected secondary: RULES vs previous super fly
    sec = contrast_rows(P, [("SUPERFLY3_RULES", "EMPN+SCNC+ALL3+TR", "Rules vs previous super fly (secondary, uncorrected)")], 1)
    for r in sec:
        r["family"] = "secondary"
    allC.extend(sec)
    C = pd.DataFrame(allC)
    pd.set_option("display.width", 260)
    print("source", src)
    print(T.round(3).to_string(index=False))
    print()
    print(C.round(4).to_string(index=False))
    if len(P):
        print()
        print(P.round(3).to_string())
    verdict = {}
    for r in allC:
        if r["family"] == "secondary":
            continue
        verdict[r["criterion"]] = "MET" if r["sig"] and r["delta"] > 0 else ("NOT MET" if r["n"] >= 8 else "INCOMPLETE")
    print()
    print("VERDICT", json.dumps(verdict))
    out = dict(table=T.to_dict("records"), contrasts=C.to_dict("records"),
               per_seed=P.reset_index().to_dict("records") if len(P) else [],
               verdict=verdict, source=src, smoke=bool(smoke))
    dest = os.path.join(OUT, "smoke_summary.json" if smoke else "summary.json")
    json.dump(out, open(dest, "w"), indent=1, default=float)
    print("wrote", dest)


if __name__ == "__main__":
    main()
