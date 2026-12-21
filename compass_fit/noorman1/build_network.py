#!/usr/bin/env python3
"""Extract the CHEMFLY CX network from FlyWire v783 proofread connections (female, frozen).
Data prep only: no activity data touched. Output: data/chemfly_net_v783.npz"""
import json, os, numpy as np, pandas as pd, pyarrow.feather as pf
from pathlib import Path

def _resolve_file(filename, env_var, box_path):
    """Path-only lookup: env, script dir, /kaggle/input/**, then the original box path."""
    cands = []
    env = os.environ.get(env_var, "").strip()
    if env:
        p = Path(env)
        cands.append(p)
        cands.append(p / filename)
    here = Path(__file__).resolve().parent
    cands.extend([here / filename, here / "data" / filename])
    kin = Path("/kaggle/input")
    if kin.exists():
        cands.extend(sorted(kin.glob(f"**/{filename}")))
    cands.append(Path(box_path))
    seen = set()
    for p in cands:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    raise FileNotFoundError(
        f"{filename} not found (tried env {env_var}, script dir, /kaggle/input/**, {box_path})"
    )

def _flybrain_root():
    cands = []
    env = os.environ.get("FLYBRAIN_ROOT", "").strip()
    if env:
        cands.append(Path(env))
    here = Path(__file__).resolve().parent
    cands.extend([here, here.parent, here.parent.parent])
    kin = Path("/kaggle/input")
    if kin.exists():
        for p in sorted(kin.glob("**/ann.tsv")):
            if p.parent.name == "data":
                cands.append(p.parent.parent)
    cands.append(Path("/workspace/flybrain"))
    seen = set()
    for p in cands:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if (p / "data" / "ann.tsv").is_file():
            return p
    raise FileNotFoundError(
        "FLYBRAIN_ROOT / data/ann.tsv not found (tried env FLYBRAIN_ROOT, script dir, /kaggle/input/**, /workspace/flybrain)"
    )

FB = _flybrain_root()
OUT = Path(__file__).resolve().parent / "data"; OUT.mkdir(exist_ok=True)
MIN_SYN = 5  # FlyWire standard edge threshold (summed over neuropils)
ann = pd.read_csv(_resolve_file("ann.tsv", "FLYWIRE_ANN", FB / "data/ann.tsv"), sep="\t", low_memory=False,
                  usecols=["root_id", "cell_type", "top_nt", "top_nt_conf", "known_nt", "side"]).drop_duplicates("root_id")
ct = ann.cell_type.fillna("").astype(str).tolist()
def fam(t):
    if t in ("EPG", "EPGt"): return "EPG"
    if t == "PEN_a(PEN1)": return "PEN_a"
    if t == "PEN_b(PEN2)": return "PEN_b"
    if t in ("PEG", "Delta7", "EL"): return t
    if t.startswith("ER"): return "ER"
    return None
ann["fam"] = [fam(t) for t in ct]
sel = ann[ann.fam.notna()].sort_values(["fam", "cell_type", "root_id"]).reset_index(drop=True)
ids = sel.root_id.to_numpy(np.int64)
tab = pf.read_table(_resolve_file(
                    "proofread_connections_783.feather",
                    "FLYWIRE_CONNECTIONS",
                    FB / "data_sources/flywire_v783/proofread_connections_783.feather"),
                    columns=["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"])
pre_all = tab.column(0).to_numpy(); post_all = tab.column(1).to_numpy()
m = np.isin(pre_all, ids) & np.isin(post_all, ids)
w = np.where(m)[0]
d = pd.DataFrame(dict(pre=pre_all[m], post=post_all[m], neuropil=tab.column(2).take(w).to_pylist(),
                      n=tab.column(3).to_numpy()[m]))
del tab, pre_all, post_all
famof = dict(zip(sel.root_id.astype(np.int64), sel.fam))
d_all = d.groupby(["pre", "post"], as_index=False).n.sum()
d_all = d_all[d_all.pre != d_all.post]  # unthresholded, used only for EPG angle embedding
# Compartment rule (structural, wiring-only): PEN_a/PEN_b/PEG take dendritic input in the PB (and NO);
# synapses ONTO them inside the EB sit on their output arbours, which TE 2020 SI finds electrically isolated
# from the PB. Those EB inputs are excluded. (EPG->PEN: EB 2,605+3,387 vs PB 253+456 synapses.)
post_f = d.post.map(famof)
n_eb_dropped = int(d.n[(post_f.isin(["PEN_a", "PEN_b", "PEG"])) & (d.neuropil == "EB")].sum())
d = d[~((post_f.isin(["PEN_a", "PEN_b", "PEG"])) & (d.neuropil == "EB"))]
d = d.groupby(["pre", "post"], as_index=False).n.sum()
d = d[(d.n >= MIN_SYN) & (d.pre != d.post)]
idx = {int(r): i for i, r in enumerate(ids)}
pre = d.pre.map(idx).to_numpy(np.int32); post = d.post.map(idx).to_numpy(np.int32); cnt = d.n.to_numpy(float)
# EPG preferred angle: Laplacian embedding of the EPG-EPG subgraph only (all neuropils). The full-compass
# Laplacian (female_compass_prob.npz) absorbs the PEN shift (dev/phi2.py: PEN in->out shift ~1 deg there vs
# +/-55 deg with EPG-only phi), so EPG phi is recomputed here from wiring alone (no activity data).
import scipy.sparse as sp
N = len(ids)
famv0 = sel.fam.to_numpy().astype(str)
epg = np.where(famv0 == "EPG")[0]; loc = {int(g): k for k, g in enumerate(epg)}
pa = d_all.pre.map(idx).to_numpy(); pb_ = d_all.post.map(idx).to_numpy(); ca = d_all.n.to_numpy(float)
e = np.isin(pa, epg) & np.isin(pb_, epg)
Aep = np.zeros((len(epg), len(epg)))
np.add.at(Aep, (np.array([loc[int(x)] for x in pa[e]]), np.array([loc[int(x)] for x in pb_[e]])), ca[e])
Aep = Aep + Aep.T
Lep = np.diag(Aep.sum(1)) - Aep
vals, vecs = np.linalg.eigh(Lep)
ang = np.arctan2(vecs[:, 2], vecs[:, 1])
# EPGs tile the EB uniformly: keep the Laplacian ORDER around the ring, assign uniform angles by rank
rank = np.argsort(np.argsort(ang))
phi = np.full(N, np.nan); phi[epg] = np.angle(np.exp(1j * (2 * np.pi * (rank + 0.5) / len(epg) - np.pi)))
famv = sel.fam.to_numpy().astype(str)
# EL phi: circular mean of presynaptic EPG phi weighted by EPG->EL synapses
isepg = famv == "EPG"
for i in np.where(np.isin(famv, ["EL", "PEN_a", "PEN_b", "PEG", "Delta7"]))[0]:  # init/readout only: mean of presynaptic EPG angles
    e = (post == i) & isepg[pre]
    if e.any():
        phi[i] = np.angle(np.sum(cnt[e] * np.exp(1j * phi[pre[e]])))
np.savez_compressed(OUT / "chemfly_net_v783.npz", root_id=ids, cell_type=sel.cell_type.to_numpy().astype(str),
                    fam=famv, side=sel.side.astype(str).str.lower().to_numpy(), top_nt=sel.top_nt.astype(str).to_numpy(),
                    top_nt_conf=sel.top_nt_conf.to_numpy(float), known_nt=sel.known_nt.astype(str).to_numpy(),
                    pre=pre, post=post, count=cnt, phi=phi)
fams = sorted(set(famv))
blk = {f"{a}->{b}": float(cnt[(famv[pre] == a) & (famv[post] == b)].sum()) for a in fams for b in fams}
meta = dict(N=int(N), eb_inputs_onto_PEN_PEG_dropped_syn=n_eb_dropped, n_edges=int(len(pre)), min_syn=MIN_SYN, fam_counts={f: int((famv == f).sum()) for f in fams},
            block_syn={k: v for k, v in blk.items() if v > 0},
            nt_by_fam={f: sel[sel.fam == f].top_nt.value_counts().to_dict() for f in fams},
            epg_lap_eigs=[float(x) for x in vals[:4]], phi_missing={f: int(np.isnan(phi[famv == f]).sum()) for f in fams})
(OUT / "chemfly_net_v783.meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(meta, indent=1))
