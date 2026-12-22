"""Build a female FlyWire mushroom-body module from local public tables.

CAVE login confirmed FlyWire v783 access. Wiring still comes from the already
downloaded Shiu Connectivity_783 table plus FlyWire annotations, because that
flat dump is the same public release.

Classes kept: Kenyon_Cell, MBON, DAN, ALPN. KC = L4 (sparse input), MBON = L5
(readout), DAN/ALPN = L2/3.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "regions" / "frankenstein" / "data" / "fly_mb_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "fly_mb_module_meta.json"
KEEP_CLASS = {"Kenyon_Cell", "MBON", "DAN", "ALPN"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--connectivity", required=True)
    p.add_argument("--annotations", required=True)
    args = p.parse_args()

    ann = pd.read_csv(
        args.annotations,
        sep="\t",
        low_memory=False,
        usecols=["root_id", "cell_class", "cell_type", "top_nt"],
    )
    mb = ann[ann.cell_class.isin(KEEP_CLASS)].drop_duplicates("root_id")
    ids = np.array(sorted(mb.root_id.astype(np.int64).unique()))
    index = pd.Series(np.arange(len(ids)), index=ids)
    meta_rows = mb.set_index("root_id")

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

    sign = np.ones(len(ids), dtype=np.int8)
    layer = np.array(["L2/3"] * len(ids), dtype="<U4")
    cell_type = np.array(["unk"] * len(ids), dtype="<U16")
    for i, rid in enumerate(ids):
        row = meta_rows.loc[int(rid)]
        cls = str(row.cell_class)
        cell_type[i] = cls[:16]
        nt = str(row.top_nt).lower() if pd.notna(row.top_nt) else ""
        if "gaba" in nt:
            sign[i] = -1
        if cls == "Kenyon_Cell":
            layer[i] = "L4"
        elif cls == "MBON":
            layer[i] = "L5"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=ids,
        sign=sign,
        layer=layer,
        cell_type=cell_type,
    )
    info = {
        "source": "FlyWire v783 Connectivity_783 + annotations; CAVE token confirmed stack access",
        "biology": "Female mushroom body: KC sparse code, MBON readout, DAN modulation, ALPN olfactory drive",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
        "classes": {k: int((cell_type == k).sum()) for k in sorted(set(cell_type.tolist()))},
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
