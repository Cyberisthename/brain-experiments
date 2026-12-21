"""EXPLORATORY mechanism / lesion analysis (not preregistered). Reuses ../flybrain_reservoir.py unchanged
(to_matrix, er, deg, narma, memcap; LEAK 0.5, RHO 0.95, same ridge). Seeds 0..5 with the main run's task rngs
(NARMA rng(s), MC rng(s+100)); manipulations that need randomness use rng(5000+s)."""
import os, sys, json, re, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import flybrain_reservoir as fr
from load_male_cx import load_male_cx
from inspect_cx import fam
SEEDS = list(range(4))  # cut 6->4 before any mechanism result existed (box overloaded)
OUT = os.path.join(HERE, "mech_out"); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "runs.jsonl")

def types_F():
    a = pd.read_csv(os.path.join(ROOT, "data/ann.tsv"), sep="\t", low_memory=False, usecols=["root_id", "cell_class", "cell_type"])
    a = a[a.cell_class == "CX"].drop_duplicates("root_id").set_index("root_id").sort_index()
    return a.cell_type.fillna("untyped").astype(str).values
def types_M():
    return pd.read_parquet(os.path.join(HERE, "male_cx_neurons.parquet")).sort_values("bodyId").type.fillna("untyped").astype(str).values

FAMS = {"EPG": ["EPG", "EPGt"], "PEN": ["PEN"], "PEG": ["PEG"], "Delta7": ["Delta7"], "PFL": ["PFL"], "ER_ring": ["ER"],
        "ExR": ["ExR"], "FB_tangential": ["FB"], "hDelta": ["hDelta"], "vDelta": ["vDelta"], "PFN_all": ["PFNp", "PFNa", "PFNm", "PFNd", "PFNv"],
        "FC_FS_FR": ["FC", "FS", "FR"]}

def remove_nodes(N, pre, post, w, drop):
    keep = np.ones(N, bool); keep[drop] = False; new = -np.ones(N, int); new[keep] = np.arange(keep.sum())
    m = keep[pre] & keep[post]; return int(keep.sum()), new[pre[m]], new[post[m]], w[m]

def dedupe(N, pre, post, w):
    key = pre.astype(np.int64) * N + post; _, k = np.unique(key, return_index=True); k = k[pre[k] != post[k]]
    return pre[k], post[k], w[k], len(pre) - len(k)

def within_type_shuffle(N, pre, post, w, types, g):
    post = post.copy(); tp = types[post]
    for t in np.unique(tp):
        i = np.where(tp == t)[0]; post[i] = post[g.permutation(i)]
    p, q, ww, nd = dedupe(N, pre, post, w); return p, q, ww, nd

def manipulations(N, pre, post, w, types, s):
    g = np.random.default_rng(5000 + s); fams = np.array([fam(t) for t in types]); M = {}
    M["REAL"] = (N, pre, post, w, {})
    for k, fl in FAMS.items():
        drop = np.where(np.isin(fams, fl))[0]; M[f"ablate_{k}"] = (*remove_nodes(N, pre, post, w, drop), {"n_removed": int(len(drop))})
    for n in [50, 600]:
        drop = g.choice(N, n, replace=False); M[f"ablate_random{n}"] = (*remove_nodes(N, pre, post, w, drop), {"n_removed": n})
    M["flip_inhib_to_exc"] = (N, pre, post, np.abs(w), {})
    m = w > 0; M["remove_inhib_edges"] = (N, pre[m], post[m], w[m], {"edges_removed": int((~m).sum())})
    M["weight_shuffle_same_topology"] = (N, pre, post, g.permutation(w), {})
    # sign shuffle across presynaptic neurons (keeps |w|, Dale; reassigns which neurons are inhibitory)
    sign_n = np.ones(N); sign_n[np.unique(pre[w < 0])] = -1; ps = g.permutation(sign_n)
    M["shuffle_neuron_signs"] = (N, pre, post, np.abs(w) * ps[pre], {})
    p, q, ww, nd = within_type_shuffle(N, pre, post, w, types, g); M["shuffle_within_type"] = (N, p, q, ww, {"dropped_dupes": nd})
    # reciprocal pairs: remove one random direction of every reciprocal pair; control removes same count of random non-reciprocal edges
    key = pre.astype(np.int64) * N + post; rkey = post.astype(np.int64) * N + pre
    rec = np.isin(key, rkey); ri = np.where(rec & (pre < post))[0]
    coin = g.random(len(ri)) < .5
    # pick, for each pair, the (pre<post) edge or its partner
    partner = {k: i for i, k in enumerate(key)}
    rm = np.array([i if c else partner[rkey[i]] for i, c in zip(ri, coin)], int)
    keep = np.ones(len(pre), bool); keep[rm] = False
    M["cut_reciprocal_one_direction"] = (N, pre[keep], post[keep], w[keep], {"edges_removed": int(len(rm))})
    nr = np.where(~rec)[0]; rm2 = g.choice(nr, min(len(rm), len(nr)), replace=False); keep2 = np.ones(len(pre), bool); keep2[rm2] = False
    M["cut_random_nonreciprocal_ctrl"] = (N, pre[keep2], post[keep2], w[keep2], {"edges_removed": int(len(rm2))})
    return M

def spectral(W):
    lam = np.linalg.eigvals(W); a = np.abs(lam); fro2 = float((W ** 2).sum())
    srt = np.sort(a)[::-1]
    return dict(rho=float(a.max()), n_abs_gt_0_9=int((a > .9).sum()), n_abs_gt_0_8=int((a > .8).sum()), n_abs_gt_0_5=int((a > .5).sum()),
                mean_abs=float(a.mean()), top10_abs=[round(float(x), 4) for x in srt[:10]],
                top5=[[round(float(l.real), 4), round(float(l.imag), 4)] for l in lam[np.argsort(-a)[:5]]],
                frac_real_pos_among_top20=float(np.mean((np.abs(lam[np.argsort(-a)[:20]].imag) < 1e-9) & (lam[np.argsort(-a)[:20]].real > 0))),
                henrici_nonnormality=float(np.sqrt(max(fro2 - (a ** 2).sum(), 0)) / np.sqrt(fro2)),
                frobenius=float(np.sqrt(fro2)), spectral_norm=float(np.linalg.norm(W, 2)))

def main():
    which = sys.argv[1:] or ["F", "M"]
    nets = {k: v for k, v in {"F": (lambda: (fr.load_cx(), types_F())), "M": (lambda: (load_male_cx(), types_M()))}.items() if k in which}
    nets = {k: f() for k, f in nets.items()}
    global LOG; LOG = os.path.join(OUT, f"runs_{'_'.join(which)}.jsonl")
    spec_path = os.path.join(OUT, f"spectral_{'_'.join(which)}.json")
    if not os.path.exists(spec_path):
        sp_ = {}
        for nm, ((N, pre, post, w), types) in nets.items():
            g = np.random.default_rng(1000)   # == main-run seed-0 null graphs
            sp_[f"{nm}-REAL"] = spectral(fr.to_matrix(N, pre, post, w))
            sp_[f"{nm}-ER"] = spectral(fr.to_matrix(N, *fr.er(N, len(pre), w, g)))
            dp, dq, dw, _ = fr.deg(N, pre, post, w, g); sp_[f"{nm}-DEG"] = spectral(fr.to_matrix(N, dp, dq, dw))
            print(nm, "spectral done", flush=True)
        json.dump(sp_, open(spec_path, "w"), indent=1)
    done = set()
    if os.path.exists(LOG):
        for l in open(LOG): d = json.loads(l); done.add((d["net"], d["manip"], d["seed"]))
    for nm, ((N, pre, post, w), types) in nets.items():
        for s in SEEDS:
            M = manipulations(N, pre, post, w, types, s)
            for k, (n, p, q, ww, meta) in M.items():
                if (nm, k, s) in done: continue
                t = time.time(); W = fr.to_matrix(n, p, q, ww)
                r = dict(net=nm, manip=k, seed=s, N=n, E=int(len(p)), **meta,
                         MemoryCapacity=fr.memcap(W, np.random.default_rng(s + 100)), NARMA10_NRMSE=fr.narma(W, np.random.default_rng(s)), sec=time.time() - t)
                open(LOG, "a").write(json.dumps(r) + "\n"); print(r, flush=True)

if __name__ == "__main__":
    main()
