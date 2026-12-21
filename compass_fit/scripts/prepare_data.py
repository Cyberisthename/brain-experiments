#!/usr/bin/env python3
"""Export compact compass-core graphs with probability-weighted signs.

Does not compute model-vs-data metrics. Read-only on malecns/ and FlyWire tables.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parents[1]
FB = Path("/workspace/flybrain")
OUT = HERE / "data"
OUT.mkdir(parents=True, exist_ok=True)

COMPASS = ["EPG", "EPGt", "PEG", "Delta7", "PEN_a(PEN1)", "PEN_b(PEN2)"]
EPG = {"EPG", "EPGt"}
PEN = {"PEN_a(PEN1)", "PEN_b(PEN2)"}
INHIB = {"gaba", "glutamate"}
EXC = {"acetylcholine", "dopamine", "serotonin", "octopamine"}
RHO = 0.95


def expected_sign(label, conf):
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return 0.0
    lab = str(label).strip().lower()
    try:
        c = float(conf)
    except (TypeError, ValueError):
        c = np.nan
    if not np.isfinite(c):
        c = 0.0
    c = float(np.clip(c, 0.0, 1.0))
    if lab in INHIB:
        return -c
    if lab in EXC:
        return +c
    return 0.0


def preferred_angles(N, pre, post, w_abs, types):
    """Unsigned symmetrized Laplacian of the compass subgraph; φ = atan2(v3, v2)."""
    ww = np.abs(np.asarray(w_abs, dtype=float))
    A = sp.csr_matrix((ww, (pre, post)), shape=(N, N))
    A = A + A.T
    n_comp, labels = connected_components(A, directed=False)
    counts = np.bincount(labels)
    keep = labels == int(np.argmax(counts))
    dropped = int((~keep).sum())
    Ak = A[keep][:, keep]
    deg = np.array(Ak.sum(axis=1)).ravel()
    L = sp.diags(deg) - Ak
    k = 4 if Ak.shape[0] > 4 else max(2, Ak.shape[0] - 1)
    vals, vecs = eigsh(L.astype(float), k=k, which="SM", tol=1e-8)
    order = np.argsort(vals)
    # skip near-zero eigenvalue
    used = [i for i in order if vals[i] > 1e-8][:2]
    if len(used) < 2:
        used = list(order[1:3]) if len(order) >= 3 else list(order[:2])
    v2 = vecs[:, used[0]]
    v3 = vecs[:, used[1]]
    phi = np.full(N, np.nan)
    idx = np.where(keep)[0]
    phi[idx] = np.arctan2(v3, v2)
    return phi, dict(n_components=int(n_comp), dropped=dropped,
                     eigs=[float(vals[i]) for i in used],
                     types_dropped={str(t): int(((~keep) & (types == t)).sum())
                                    for t in np.unique(types)})


def to_dense_scaled(N, pre, post, w, rho=RHO):
    W = sp.csr_matrix((np.asarray(w, float), (post, pre)), shape=(N, N))
    # largest-magnitude eigenvalue
    from scipy.sparse.linalg import eigs
    r = abs(eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=8000, tol=1e-6)[0])
    r = float(r) if np.isfinite(r) and r > 1e-12 else 1.0
    return (W * (rho / r)).toarray(), r


def export_male():
    neu = pd.read_parquet(FB / "malecns/male_cx_neurons.parquet")
    # NT table (body-level)
    nt = pd.read_feather(FB / "malecns/data/body-neurotransmitters-male-cns-v1.0.feather")
    nt = nt.drop_duplicates("body")
    neu = neu.merge(nt[["body", "predicted_nt", "predicted_nt_confidence",
                        "consensus_nt", "celltype_predicted_nt",
                        "celltype_predicted_nt_confidence"]],
                    left_on="bodyId", right_on="body", how="left")
    # Full CX edge list from existing snapshot (do not reread 1GB feather)
    z = np.load(FB / "activity_validation/connectome_snapshots/male_cx_graph.npz", allow_pickle=False)
    # snapshot stores body_ids, pre_idx, post_idx, signed_weight (HARD signs)
    # recover unsigned counts from signed_weight / hard sign
    body_ids = z["body_ids"]
    # align neu to body_ids order
    neu = neu.set_index("bodyId").reindex(body_ids).reset_index()
    assert len(neu) == len(body_ids)
    types_all = neu["type"].astype(str).to_numpy()
    mask = np.isin(types_all, COMPASS)
    idx_keep = np.where(mask)[0]
    remap = -np.ones(len(body_ids), dtype=int)
    remap[idx_keep] = np.arange(len(idx_keep))
    pre = remap[z["pre_idx"]]
    post = remap[z["post_idx"]]
    ok = (pre >= 0) & (post >= 0)
    pre, post = pre[ok], post[ok]
    # unsigned counts: abs of snapshot signed weights (hard-signed synapse counts)
    count = np.abs(z["signed_weight"][ok].astype(float))
    sub = neu.iloc[idx_keep].reset_index(drop=True)
    types = sub["type"].astype(str).to_numpy()
    sides = sub["somaSide"].astype(str).str.upper().to_numpy()
    labels = sub["predicted_nt"]
    confs = sub["predicted_nt_confidence"]
    signs = np.array([expected_sign(l, c) for l, c in zip(labels, confs)], float)
    w_signed = count * signs[pre]
    w_unsigned = count.copy()
    N = len(idx_keep)
    phi, lap = preferred_angles(N, pre, post, w_unsigned, types)
    W_s, r_s = to_dense_scaled(N, pre, post, w_signed)
    W_u, r_u = to_dense_scaled(N, pre, post, w_unsigned)
    meta = dict(
        sex="male", source="MaleCNS v1.0 CX snapshot + body-neurotransmitters feather",
        N=int(N), n_edges=int(len(pre)),
        type_counts={t: int((types == t).sum()) for t in COMPASS},
        n_exc_pred=int((signs > 0).sum()), n_inh_pred=int((signs < 0).sum()),
        n_zero_pred=int((signs == 0).sum()),
        sign_mean=float(np.mean(signs)),
        radius_unsigned_raw=float(r_u), radius_signed_raw=float(r_s),
        laplacian=lap,
        nt_rule="expected_sign from predicted_nt * predicted_nt_confidence",
    )
    out = OUT / "male_compass_prob.npz"
    np.savez_compressed(
        out,
        body_id=sub["bodyId"].to_numpy(),
        types=types,
        side=sides,
        nt_label=np.array(labels.astype(str).fillna("missing")),
        nt_conf=pd.to_numeric(confs, errors="coerce").fillna(0).to_numpy(),
        expected_sign=signs,
        pre=pre.astype(np.int32), post=post.astype(np.int32),
        count=count.astype(np.float32),
        w_signed=w_signed.astype(np.float32),
        W_signed=W_s.astype(np.float32),
        W_unsigned=W_u.astype(np.float32),
        phi=phi.astype(np.float64),
        epg_mask=np.isin(types, list(EPG)),
        pen_mask=np.isin(types, list(PEN)),
        pen_left=np.isin(types, list(PEN)) & np.isin(sides, ["L", "LEFT"]),
        pen_right=np.isin(types, list(PEN)) & np.isin(sides, ["R", "RIGHT"]),
        meta=json.dumps(meta),
    )
    print("wrote", out, "N", N, "edges", len(pre), "meta", meta)
    return meta


def export_female():
    sys.path.insert(0, str(FB))
    import flybrain_reservoir as fr
    Ncx, pre_c, post_c, w_hard = fr.load_cx()
    types_z = np.load(FB / "regions/compass/data/fly_cx_types.npz", allow_pickle=True)
    root = types_z["root_id"]
    types_all = types_z["cell_type"].astype(str)
    assert len(root) == Ncx
    # verify load_cx id order matches types file
    # load_cx sorts root ids of CX class; types file was verified in earlier prereg
    ann = pd.read_csv(FB / "data/ann.tsv", sep="\t", low_memory=False,
                      usecols=["root_id", "cell_class", "cell_type", "top_nt",
                               "top_nt_conf", "side"])
    ann = ann[ann.cell_class == "CX"].drop_duplicates("root_id")
    ann = ann.set_index("root_id").reindex(root).reset_index()
    # edge counts: female load_cx returns Excitatory x Connectivity (signed hard).
    # Need raw Connectivity. Re-read parquet for CX compass only.
    conn = pd.read_parquet(
        FB / "data/Drosophila_brain_model/Connectivity_783.parquet",
        columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity"],
    )
    mask = np.isin(types_all, COMPASS)
    ids = root[mask]
    idset = set(ids.tolist())
    d = conn[conn.Presynaptic_ID.isin(idset) & conn.Postsynaptic_ID.isin(idset)]
    d = d[d.Presynaptic_ID != d.Postsynaptic_ID]
    idx = {int(r): i for i, r in enumerate(ids)}
    pre = d.Presynaptic_ID.map(idx).to_numpy()
    post = d.Postsynaptic_ID.map(idx).to_numpy()
    count = d.Connectivity.to_numpy(dtype=float)
    sub_types = types_all[mask]
    sub_ann = ann.iloc[np.where(mask)[0]].reset_index(drop=True)
    # safety: root alignment
    if not np.array_equal(sub_ann["root_id"].to_numpy(), ids):
        # reindex explicitly
        sub_ann = ann.set_index("root_id").reindex(ids).reset_index()
    sides = sub_ann["side"].astype(str).str.lower().to_numpy()
    labels = sub_ann["top_nt"]
    confs = sub_ann["top_nt_conf"]
    signs = np.array([expected_sign(l, c) for l, c in zip(labels, confs)], float)
    w_signed = count * signs[pre]
    N = len(ids)
    types = sub_types
    phi, lap = preferred_angles(N, pre, post, count, types)
    W_s, r_s = to_dense_scaled(N, pre, post, w_signed)
    W_u, r_u = to_dense_scaled(N, pre, post, count)
    meta = dict(
        sex="female", source="FlyWire v783 Connectivity_783 + ann.tsv top_nt/top_nt_conf/side",
        N=int(N), n_edges=int(len(pre)),
        type_counts={t: int((types == t).sum()) for t in COMPASS},
        n_exc_pred=int((signs > 0).sum()), n_inh_pred=int((signs < 0).sum()),
        n_zero_pred=int((signs == 0).sum()),
        sign_mean=float(np.mean(signs)),
        radius_unsigned_raw=float(r_u), radius_signed_raw=float(r_s),
        laplacian=lap,
        nt_rule="expected_sign from top_nt * top_nt_conf",
    )
    out = OUT / "female_compass_prob.npz"
    np.savez_compressed(
        out,
        body_id=ids.astype(np.int64),
        types=types,
        side=sides,
        nt_label=np.array(labels.astype(str).fillna("missing")),
        nt_conf=pd.to_numeric(confs, errors="coerce").fillna(0).to_numpy(),
        expected_sign=signs,
        pre=pre.astype(np.int32), post=post.astype(np.int32),
        count=count.astype(np.float32),
        w_signed=w_signed.astype(np.float32),
        W_signed=W_s.astype(np.float32),
        W_unsigned=W_u.astype(np.float32),
        phi=phi.astype(np.float64),
        epg_mask=np.isin(types, list(EPG)),
        pen_mask=np.isin(types, list(PEN)),
        pen_left=np.isin(types, list(PEN)) & np.isin(sides, ["l", "left"]),
        pen_right=np.isin(types, list(PEN)) & np.isin(sides, ["r", "right"]),
        meta=json.dumps(meta),
    )
    print("wrote", out, "N", N, "edges", len(pre), "meta", meta)
    return meta


def main():
    m = export_male()
    f = export_female()
    (OUT / "sign_export_meta.json").write_text(json.dumps({"male": m, "female": f}, indent=2, default=str))
    print("done")


if __name__ == "__main__":
    main()
