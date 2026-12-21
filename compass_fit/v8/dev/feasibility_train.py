"""v8 pre-freeze feasibility: TRAIN flies only. Perfect integrator under each kernel in the v8 grid;
can any setting reach train data gain_slope within ORACLE_TOL? Test-split trials are dropped before any metric."""
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import run_v8 as R
from multiprocessing import get_context
trials, al = R.load_all()
train = [t for t in trials if t["cond"] == "Dark" and t["split"] == "train"]
del trials
R.G_TRIALS["train"] = train; R.G_AL.update(al)
dfm, dtr = R.summarize(R.v3.data_rows(train, al)[lambda d: d.split == "train"])
grid = [(d, a, b) for d in R.D_GRID for (a, b) in R.FILTERS]
with get_context("fork").Pool(5) as pool:
    res = pool.map(R._fit_job, grid)
rows = []
for kp, sm in res:
    loss = ((sm["gain_slope"] - dtr["gain_slope"]) / R.FIT_SCALE_GS) ** 2 + ((sm["delay_s"] - dtr["delay_s"]) / R.FIT_SCALE_DELAY) ** 2
    rows.append(dict(d=kp[0], tau_on=kp[1], tau_off=kp[2], gs=sm["gain_slope"], corr=sm["corr_w"], delay=sm["delay_s"], loss=loss))
df = pd.DataFrame(rows).sort_values("loss"); df.to_csv(HERE / "dev/feasibility_train.csv", index=False)
best = df.iloc[0]
ok = abs(best.gs - dtr["gain_slope"]) <= R.ORACLE_TOL and best["corr"] > 0
n_ok = int(((df.gs - dtr["gain_slope"]).abs() <= R.ORACLE_TOL).sum())
out = dict(data_train=dict(gs=dtr["gain_slope"], delay=dtr["delay_s"], corr=dtr["corr_w"]), best=best.to_dict(),
           feasible_best=bool(ok), n_settings_within_tol=n_ok, n_settings=len(df))
json.dump(out, open(HERE / "dev/feasibility_train.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print(df.head(12).to_string())
print(df[df.tau_off == 0].sort_values("d").to_string())
