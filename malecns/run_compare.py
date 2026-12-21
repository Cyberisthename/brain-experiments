"""Run the frozen PREREG.md comparison once. Wraps ../flybrain_reservoir.py unchanged."""
import os, sys, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import flybrain_reservoir as fr
from load_male_cx import load_male_cx
SEEDS = list(range(12))

def topk(N, pre, post, w, k):
    r = np.random.default_rng(12345).random(len(w))
    order = np.lexsort((r, -np.abs(w)))[:k]
    return N, pre[order], post[order], w[order]

def main():
    t0w = fr.bench.make_regression_target(fr.bench.RNG_SEED)[3]
    F = fr.load_cx(); M = load_male_cx(); MT = topk(*M, len(F[1]))
    nets = {"F": F, "M": M, "MT": MT}
    rows = []; info = {}
    prev = os.path.join(HERE, "results_main/results.csv")   # crash-resume only: identical settings, deterministic per (net, seed)
    done = set()
    if os.path.exists(prev):
        pdf = pd.read_csv(prev); rows = pdf.to_dict("records"); done = set(zip(pdf.net, pdf.seed))
    os.makedirs(os.path.join(HERE, "results_main"), exist_ok=True)
    for name, (N, pre, post, w) in nets.items():
        E = len(pre); info[name] = dict(N=N, E=E, exc=int((w > 0).sum()), inh=int((w < 0).sum()), syn=float(np.abs(w).sum()), deg_dropped=[])
        Wreal = fr.to_matrix(N, pre, post, w)
        for s in SEEDS:
            g = np.random.default_rng(1000 + s)
            if (name, s) in done:
                continue
            mats = {"REAL": Wreal, "ER": fr.to_matrix(N, *fr.er(N, E, w, g))}
            dp, dq, dw, nd = fr.deg(N, pre, post, w, g); info[name]["deg_dropped"].append(int(nd))
            mats["DEG"] = fr.to_matrix(N, dp, dq, dw)
            for c, W in mats.items():
                r = {"net": name, "seed": s, "cond": c,
                     "NARMA10_NRMSE": fr.narma(W, np.random.default_rng(s)),
                     "MemoryCapacity": fr.memcap(W, np.random.default_rng(s + 100)),
                     "T0_MSE": fr.teacher_task(W, np.random.default_rng(s + 200), [t0w])}
                rows.append(r); print(r, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(HERE, "results_main/results.csv"), index=False)
    json.dump(info, open(os.path.join(HERE, "results_main/net_info.json"), "w"), indent=1)

if __name__ == "__main__":
    t = time.time(); main(); print("elapsed_s", time.time() - t)
