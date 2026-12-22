"""Rebuild the FlyWire v783 central-complex module from local public tables.

Inputs (not committed):
  Connectivity_783.parquet  Shiu et al. 2024, signed synapse counts
  ann.tsv                   FlyWire annotations, cell_class == CX

Writes regions/frankenstein/data/fly_cx_module.npz in the frankenstein schema.
Layer labels are a proxy: CX has no cortical layers. Bridge code falls back
when L4/L5 are absent.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "regions" / "frankenstein" / "data" / "fly_cx_module.npz"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--connectivity", required=True)
    p.add_argument("--annotations", required=True)
    args = p.parse_args()

    ann = pd.read_csv(
        args.annotations,
        sep="\t",
        low_memory=False,
        usecols=["root_id", "cell_class", "cell_type"],
    )
    cx = ann[ann.cell_class == "CX"].drop_duplicates("root_id")
    ids = np.array(sorted(cx.root_id.astype(np.int64).unique()))
    index = pd.Series(np.arange(len(ids)), index=ids)
    types = cx.set_index("root_id").cell_type.astype(str)

    edges = pd.read_parquet(
        args.connectivity,
        columns=["Presynaptic_ID", "Postsynaptic_ID", "Excitatory x Connectivity"],
    )
    edges = edges[edges.Presynaptic_ID.isin(index.index) & edges.Postsynaptic_ID.isin(index.index)]
    pre = index[edges.Presynaptic_ID].to_numpy()
    post = index[edges.Postsynaptic_ID].to_numpy()
    weight = edges["Excitatory x Connectivity"].to_numpy(dtype=np.float64)
    keep = pre != post
    W = sp.coo_matrix((weight[keep], (post[keep], pre[keep])), shape=(len(ids), len(ids))).tocsr()
    W.sum_duplicates()

    # Presynaptic sign from the signed outgoing weights already in the Shiu table.
    out_sign = np.ones(len(ids), dtype=np.int8)
    coo = W.tocoo()
    pos = np.zeros(len(ids))
    neg = np.zeros(len(ids))
    for r, c, v in zip(coo.row, coo.col, coo.data):
        if v >= 0:
            pos[c] += abs(v)
        else:
            neg[c] += abs(v)
    out_sign[neg > pos] = -1

    cell_type = np.array([types.get(int(i), "unk") for i in ids])
    layer = np.array(["CX"] * len(ids))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data,
        W_indices=W.indices,
        W_indptr=W.indptr,
        W_shape=np.array(W.shape),
        root_id=ids,
        sign=out_sign,
        layer=layer,
        cell_type=cell_type,
    )
    print(
        f"fly CX N={W.shape[0]} nnz={W.nnz} E={(out_sign == 1).sum()} I={(out_sign == -1).sum()} -> {OUT}"
    )


if __name__ == "__main__":
    main()
