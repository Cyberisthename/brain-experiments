"""Build a MALE-CX version of the EMPN circuit (read-only use of /workspace/flybrain/malecns/male_cx_graph.npz).
CX block (FlyWire 2875) is replaced by the MaleCNS v1.0 CX (2950, internal signed synapse counts).
Non-CX <-> CX edges keep their FlyWire weights and are re-attached by cell type (exact type, else CX family):
each female external edge goes to a uniformly random male neuron of the same key (per-type totals preserved).
Female CX neurons whose key has no male match lose their external edges (reported). Whole circuit is then
scaled to spectral radius 1 x 0.95, exactly like build_circuit.py."""
import os, re, numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import eigs
ROOT = os.environ.get("FLYBRAIN_ROOT", "/workspace/flybrain")
FAM = r'(hDelta|vDelta|Delta7|ExR|EPGt|EPG|PEN|PEG|PFNp|PFNa|PFNm|PFNd|PFNv|PFL|PFR|PFG|FB|FC|FS|FR|ER|LNO|GLNO|LCNO|SAF|SA|SPS-PB|LPsP|IbSpsP|P1-9|P6-8)'
def fam(t):
    if not isinstance(t, str) or t in ("nan", "None", ""): return "untyped"
    m = re.match(FAM, t); return m.group(1) if m else "other"

def build(seed=0):
    rng = np.random.default_rng(424242 + seed)
    M = np.load(f"{ROOT}/regions/empn/out/circuit_meta.npz", allow_pickle=True)
    Wf = sp.load_npz(f"{ROOT}/regions/empn/out/circuit.npz").tocoo()   # unit radius (before x0.95)
    grp = M["group"].astype(str); fcx = np.where(grp == "CX")[0]; non = np.where(grp != "CX")[0]
    a = pd.read_csv(f"{ROOT}/data/ann.tsv", sep="\t", usecols=["root_id", "cell_type"], low_memory=False).drop_duplicates("root_id").set_index("root_id").cell_type
    ftype = a.reindex(M["root_id"][fcx]).astype(str).values
    z = np.load(f"{ROOT}/malecns/male_cx_graph.npz", allow_pickle=True)
    mtype = z["types"].astype(str); nM = len(mtype)
    # female CX lives at 0..2874 (build order); new layout: male CX at 0..nM-1, others shifted
    assert (fcx == np.arange(len(fcx))).all()
    shift = nM - len(fcx); N = len(grp) + shift
    newgrp = np.r_[np.array(["CX"] * nM), grp[non]]
    by_type = pd.Series(np.arange(nM)).groupby(mtype).apply(list).to_dict()
    mfam = np.array([fam(t) for t in mtype])
    by_fam = pd.Series(np.arange(nM)).groupby(mfam).apply(list).to_dict()
    key = []
    for t in ftype:
        if t in by_type: key.append(("t", t))
        elif fam(t) in by_fam and fam(t) not in ("other", "untyped"): key.append(("f", fam(t)))
        else: key.append(None)
    def pick(i):
        k = key[i]
        if k is None: return -1
        pool = by_type[k[1]] if k[0] == "t" else by_fam[k[1]]
        return pool[int(rng.integers(len(pool)))]
    r, c, w = Wf.row, Wf.col, Wf.data
    isr, isc = r < len(fcx), c < len(fcx)
    rows, cols, vals = [], [], []
    ext = ~(isr & isc)
    lost = 0
    for rr, cc, ww in zip(r[ext], c[ext], w[ext]):
        if rr < len(fcx): rr = pick(rr)
        else: rr = rr + shift
        if cc < len(fcx): cc = pick(cc)
        else: cc = cc + shift
        if rr < 0 or cc < 0: lost += 1; continue
        rows.append(rr); cols.append(cc); vals.append(ww)
    # female units: W was scaled by 1/r_f; restore synapse units for external edges, then add male internal
    rf = float(np.load(f"{ROOT}/regions/superfly2/out/female_radius.npy")) if os.path.exists(f"{ROOT}/regions/superfly2/out/female_radius.npy") else None
    ext_vals = np.array(vals)
    # use ratio of female CX internal mean |w| to male internal mean |w| to put male block in same units as the scaled female
    f_int = np.abs(w[isr & isc]).mean(); m_int = np.abs(z["signed_weight"]).mean()
    mvals = z["signed_weight"] * (f_int / m_int)
    R = np.r_[np.array(rows, int), z["post_idx"]]; C = np.r_[np.array(cols, int), z["pre_idx"]]; Vv = np.r_[ext_vals, mvals]
    W = sp.csr_matrix((Vv, (R, C)), shape=(N, N)); W.sum_duplicates()
    rad = abs(eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=20000, tol=1e-6)[0])
    W = (W / rad).tocsr() * 0.95
    IX = {k: np.where(newgrp == k)[0] for k in np.unique(newgrp)}
    cx = IX["CX"]
    CXT = {"EPG": cx[np.isin(mtype, ["EPG", "PEG", "EPGt"])], "FBT": cx[pd.Series(mtype).str.match(r"^FB\d").values], "RCX": cx}
    info = dict(N=N, nM=nM, ext_edges=int(ext.sum()), ext_lost=lost, frac_female_cx_typed_match=float(np.mean([k is not None and k[0] == "t" for k in key])),
                frac_family_match=float(np.mean([k is not None and k[0] == "f" for k in key])), frac_unmatched=float(np.mean([k is None for k in key])),
                n_epg=len(CXT["EPG"]), nnz=int(W.nnz), male_scale=float(f_int / m_int), types=mtype)
    return W, newgrp, IX, CXT, info

if __name__ == "__main__":
    import json; W, g, IX, CXT, info = build(0); print(json.dumps(info))
