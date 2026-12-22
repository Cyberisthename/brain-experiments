"""Build MaleCNS mushroom-body module (KC / MBON / DAN by class+type).

Biology: insect associative learning circuit — sparse Kenyon-cell coding with
MBON readout and dopaminergic (DAN) modulation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

RAW = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-extra")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "regions" / "frankenstein" / "data" / "male_mb_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "male_mb_module_meta.json"

MB_CLASSES = {"MBON", "DAN", "KC", "MBIN"}
MB_TYPE_PREFIX = ("MBON", "DAN", "KC", "MBIN", "PAM", "PPL")


def main() -> None:
    ann = pd.read_feather(RAW / "male-ann.feather")
    cls = ann["class"].fillna("").astype(str)
    typ = ann["type"].fillna("").astype(str)
    keep_mask = cls.isin(MB_CLASSES) | typ.map(lambda t: any(str(t).startswith(p) for p in MB_TYPE_PREFIX))
    mb = ann.loc[keep_mask, ["bodyId", "type", "class"]].copy()
    ids = mb["bodyId"].astype(np.int64).to_numpy()
    idx = {int(b): i for i, b in enumerate(ids)}
    id_set = set(idx)
    print(f"filtering {len(ids)} MB neurons from weight table…", flush=True)

    nt = pd.read_feather(RAW / "male-nt.feather").set_index("body")
    signs = []
    layer = []
    cell_type = []
    for b, t, c in zip(mb["bodyId"], mb["type"].astype(str), mb["class"].astype(str)):
        label = t if t != "nan" else (c if c != "nan" else "unk")
        cell_type.append(label)
        if c == "KC" or label.startswith("KC"):
            layer.append("L4")
        elif c == "MBON" or label.startswith("MBON"):
            layer.append("L5")
        else:
            layer.append("L2/3")
        if int(b) in nt.index:
            cons = str(nt.loc[int(b), "consensus_nt"]).lower()
        else:
            cons = ""
        signs.append(-1 if "gaba" in cons else 1)
    signs = np.array(signs, dtype=np.int8)
    layer = np.array(layer, dtype="<U4")
    cell_type = np.array(cell_type)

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
        "source": "MaleCNS v1.0 MB classes from flat connectome",
        "biology": "Mushroom body: sparse KC coding, MBON readout, DAN modulation",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
        "E": int((signs == 1).sum()),
        "I": int((signs == -1).sum()),
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
