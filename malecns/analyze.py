"""Analysis exactly as frozen in PREREG.md."""
import os, json, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "results_main/results.csv"))
TASKS = {"MemoryCapacity": +1, "NARMA10_NRMSE": -1, "T0_MSE": -1}   # +1 higher better
ALPHA = 0.05 / 15
ROUND1 = {("REAL","MemoryCapacity"):8.84,("ER","MemoryCapacity"):4.27,("DEG","MemoryCapacity"):6.53,
          ("REAL","NARMA10_NRMSE"):.504,("ER","NARMA10_NRMSE"):.466,("DEG","NARMA10_NRMSE"):.443,
          ("REAL","T0_MSE"):.0620,("ER","T0_MSE"):.0356,("DEG","T0_MSE"):.0430}
def v(net, cond, m): return df[(df.net == net) & (df.cond == cond)].sort_values("seed")[m].values
def mw(a, b): return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
out = {"alpha": ALPHA, "means": {}, "repro": {}, "tests": {}}
for net in ["F", "M", "MT"]:
    for c in ["REAL", "ER", "DEG"]:
        for m in TASKS: out["means"][f"{net}-{c}-{m}"] = [float(v(net,c,m).mean()), float(v(net,c,m).std(ddof=1))]
for (c, m), ref in ROUND1.items():
    x = v("F", c, m).mean(); out["repro"][f"{c}-{m}"] = dict(now=float(x), round1=ref, rel=float(x/ref-1), ok=bool(abs(x/ref-1) <= .02))
def family(male):
    T = {}
    # H1: MC REAL > ER, DEG
    for c in ["ER", "DEG"]:
        a, b = v(male,"REAL","MemoryCapacity"), v(male,c,"MemoryCapacity"); p = mw(a,b)
        T[f"H1 MC REAL>{c}"] = dict(p=p, dir_ok=bool(np.median(a) > np.median(b)), pass_=bool(p < ALPHA and np.median(a) > np.median(b)))
    # H2: NARMA/T0 REAL worse (higher)
    for m in ["NARMA10_NRMSE", "T0_MSE"]:
        for c in ["ER", "DEG"]:
            a, b = v(male,"REAL",m), v(male,c,m); p = mw(a,b)
            T[f"H2 {m} REAL worse than {c}"] = dict(p=p, dir_ok=bool(np.median(a) > np.median(b)), pass_=bool(p < ALPHA and np.median(a) > np.median(b)))
    # H3: ratios REAL/null per seed, male vs female
    for m in TASKS:
        for c in ["ER", "DEG"]:
            rm = v(male,"REAL",m)/v(male,c,m); rf = v("F","REAL",m)/v("F",c,m); p = mw(rm, rf)
            d = float(np.median(rm) - np.median(rf)); rel = d/abs(np.median(rf))
            T[f"H3 {m} REAL/{c} ratio M vs F"] = dict(p=p, median_male=float(np.median(rm)), median_female=float(np.median(rf)), rel_diff=float(rel),
                                                     meaningful=bool(p < ALPHA and abs(rel) >= .10))
    for m in TASKS:
        a, b = v(male,"REAL",m), v("F","REAL",m); p = mw(a,b); rel = float((np.median(a)-np.median(b))/abs(np.median(b)))
        T[f"H4 {m} REAL M vs F"] = dict(p=p, median_male=float(np.median(a)), median_female=float(np.median(b)), rel_diff=rel, meaningful=bool(p < ALPHA and abs(rel) >= .10))
    return T
out["tests"]["M"] = family("M"); out["tests"]["MT"] = family("MT")
def verdict(T):
    h1 = all(T[k]["pass_"] for k in T if k.startswith("H1")); h2 = sum(T[k]["pass_"] for k in T if k.startswith("H2"))
    return ("replicates" if h1 and h2 >= 3 else "partial" if h1 else "not replicated"), int(h2)
out["verdict_signature"] = {k: verdict(out["tests"][k]) for k in ["M", "MT"]}
sexdiff = []
for k in out["tests"]["M"]:
    if k.startswith("H3"):
        a, b = out["tests"]["M"][k], out["tests"]["MT"][k]
        if a["meaningful"] and b["meaningful"] and np.sign(a["rel_diff"]) == np.sign(b["rel_diff"]): sexdiff.append(k)
out["verdict_sexdiff"] = sexdiff or "no evidence of a sex difference beyond wiring density"
json.dump(out, open(os.path.join(HERE, "results_main/analysis.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
