"""EXPLORATORY: is the MC/NARMA pattern explained by effective coupling strength (bulk gain) rather than wiring?
Same tasks/seeds/null-graph rngs as main run; ER/DEG rescaled to REAL's Frobenius norm (instead of rho=0.95),
and REAL rescaled up to the seed's DEG Frobenius norm."""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import flybrain_reservoir as fr
from load_male_cx import load_male_cx
LOG = os.path.join(HERE, "mech_out", "gain_match.jsonl")
DONE = set()
if os.path.exists(LOG):
    for l in open(LOG): d = json.loads(l); DONE.add((d["net"], d["manip"], d["seed"]))
def fro(W): return float(np.sqrt((W ** 2).sum()))
def rho(W): return float(np.max(np.abs(np.linalg.eigvals(W))))
for nm, (N, pre, post, w) in {"F": fr.load_cx(), "M": load_male_cx()}.items():
    R = fr.to_matrix(N, pre, post, w); fR = fro(R)
    for s in range(4):
        g = np.random.default_rng(1000 + s)
        E_ = fr.to_matrix(N, *fr.er(N, len(pre), w, g)); dp, dq, dw, _ = fr.deg(N, pre, post, w, g); D_ = fr.to_matrix(N, dp, dq, dw)
        mats = {"ER_froMatchREAL": E_ * fR / fro(E_), "DEG_froMatchREAL": D_ * fR / fro(D_), "REAL_froMatchDEG": R * fro(D_) / fR}
        for k, W in mats.items():
            if (nm, k, s) in DONE: continue
            t = time.time()
            r = dict(net=nm, manip=k, seed=s, fro=fro(W), rho_after=rho(W), MemoryCapacity=fr.memcap(W, np.random.default_rng(s + 100)),
                     NARMA10_NRMSE=fr.narma(W, np.random.default_rng(s)), sec=time.time() - t)
            open(LOG, "a").write(json.dumps(r) + "\n"); print(r, flush=True)
