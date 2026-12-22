"""Build a MaleCNS central-complex module from the public Janelia flat tables.

Uses body annotations with class == CX and the segment-to-segment weight graph.
Signs come from consensus neurotransmitter: GABA negative, everything else positive.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

RAW = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-extra")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "regions" / "frankenstein" / "data" / "male_cx_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "male_cx_module_meta.json"


def main() -> None:
    ann = pd.read_feather(RAW / "male-ann.feather")
    cx = ann[ann["class"].astype(str) == "CX"][["bodyId", "type", "superclass"]].copy()
    ids = cx["bodyId"].astype(np.int64).to_numpy()
    idx = {int(b): i for i, b in enumerate(ids)}
    id_set = set(idx)

    nt = pd.read_feather(RAW / "male-nt.feather")
    nt = nt.set_index("body")
    signs = []
    cell_type = []
    for b, t in zip(cx["bodyId"], cx["type"].astype(str)):
        cell_type.append(t if t != "nan" else "unk")
        if int(b) in nt.index:
            cons = str(nt.loc[int(b), "consensus_nt"]).lower()
        else:
            cons = ""
        signs.append(-1 if "gaba" in cons else 1)
    signs = np.array(signs, dtype=np.int8)
    cell_type = np.array(cell_type)
    layer = np.array(["CX"] * len(ids))

    print(f"filtering {len(ids)} CX neurons from weight table…", flush=True)
    w = pd.read_feather(RAW / "male-weights.feather", columns=["body_pre", "body_post", "weight"])
    m = w["body_pre"].isin(id_set) & w["body_post"].isin(id_set) & (w["body_pre"] != w["body_post"])
    w = w.loc[m]
    print(f"kept edges {len(w)}", flush=True)
    pre = w["body_pre"].map(idx).to_numpy()
    post = w["body_post"].map(idx).to_numpy()
    weight = w["weight"].to_numpy(dtype=np.float64) * signs[pre].astype(np.float64)
    W = sp.coo_matrix((weight, (post, pre)), shape=(len(ids), len(ids))).tocsr()
    W.sum_duplicates()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=ids,
        sign=signs,
        layer=layer,
        cell_type=cell_type,
    )
    meta = {
        "source": "MaleCNS v1.0 flat connectome",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "E": int((signs == 1).sum()),
        "I": int((signs == -1).sum()),
        "type_counts": dict(Counter(cell_type.tolist()).most_common(20)),
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
