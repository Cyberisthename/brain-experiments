import json, numpy as np, pandas as pd
from scipy import stats
rows = [json.loads(l) for f in ["mech_out/runs_F.jsonl", "mech_out/runs_M.jsonl", "mech_out/gain_match.jsonl"] for l in open(f)]
d = pd.DataFrame(rows).drop_duplicates(["net", "manip", "seed"])
main = pd.read_csv("results_main/results.csv"); main = main[main.seed < 4]
for c in ["ER", "DEG"]:
    x = main[(main.cond == c) & main.net.isin(["F", "M"])][["net", "seed", "MemoryCapacity", "NARMA10_NRMSE"]].assign(manip=c + "_null(main run)")
    d = pd.concat([d, x])
def ci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return (float(x.mean()), np.nan)
    return (float(x.mean()), float(stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)))
out = []
for (net, m), g in d.groupby(["net", "manip"]):
    real = d[(d.net == net) & (d.manip == "REAL")].set_index("seed")
    g = g.set_index("seed"); common = g.index.intersection(real.index)
    r = dict(net=net, manip=m, n=len(g))
    for k in ["MemoryCapacity", "NARMA10_NRMSE"]:
        r[k] = "%.2f ± %.2f" % ci(g[k]) if k == "MemoryCapacity" else "%.3f ± %.3f" % ci(g[k])
        dd = g.loc[common, k] - real.loc[common, k]
        r["d_" + k[:5]] = ("%+.2f ± %.2f" if k == "MemoryCapacity" else "%+.3f ± %.3f") % ci(dd) if len(dd) else ""
    out.append(r)
t = pd.DataFrame(out); print(t.to_string(index=False)); t.to_csv("mech_out/mech_summary.csv", index=False)
