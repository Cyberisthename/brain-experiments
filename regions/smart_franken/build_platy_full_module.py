"""Build full Platynereis dumerilii whole-body larva connectome (Verasztó 2025).

Biology: segmented marine annelid larva with mushroom-body homologs, sensory→
interneuron→motor chains for ciliary swimming and phototaxis. Adjacency matrix
from the Jékely lab GitHub compendium (neuron-named rows/cols).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-animals\platy_full")
OUT = ROOT / "regions" / "frankenstein" / "data" / "platy_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "platy_module_meta.json"
KEEP = 2000


def main() -> None:
    adj = pd.read_csv(RAW / "full_connectome_adjacency_matrix.csv", index_col=0)
    names = [str(x) for x in adj.index.tolist()]
    mat = adj.to_numpy(dtype=np.float64)
    # Drop empty isolates.
    keep_mask = (mat.sum(axis=0) + mat.sum(axis=1)) > 0
    mat = mat[np.ix_(keep_mask, keep_mask)]
    names = [n for n, k in zip(names, keep_mask) if k]
    # Subsample densest nodes if oversized.
    if len(names) > KEEP:
        deg = mat.sum(axis=0) + mat.sum(axis=1)
        top = np.argsort(-deg)[:KEEP]
        top = np.sort(top)
        mat = mat[np.ix_(top, top)]
        names = [names[i] for i in top]
    # W[post, pre]
    W = sp.csr_matrix(mat.T)
    W.eliminate_zeros()
    n = W.shape[0]
    layer = np.array(["L2/3"] * n, dtype="<U4")
    cell_type = np.array(["inter"] * n, dtype="<U8")
    sign = np.ones(n, dtype=np.int8)
    for i, nm in enumerate(names):
        u = nm.upper()
        if u.startswith("SN") or "PRC" in u or u.startswith("SNMB") or "SENS" in u:
            layer[i] = "L4"
            cell_type[i] = "sensory"
        elif u.startswith("MN") or "MOTOR" in u or u.startswith("CIM") or "GLAND" in u:
            layer[i] = "L5"
            cell_type[i] = "motor"
        elif "INMB" in u or u.startswith("IN") or "MB" in u:
            layer[i] = "L2/3"
            cell_type[i] = "inter"
    # Ensure ports exist.
    if (layer == "L4").sum() == 0 or (layer == "L5").sum() == 0:
        out_s = np.asarray(W.sum(axis=0)).ravel()
        in_s = np.asarray(W.sum(axis=1)).ravel()
        for i in range(n):
            if out_s[i] >= np.quantile(out_s, 0.7) and out_s[i] >= in_s[i]:
                layer[i] = "L4"
                cell_type[i] = "sensory"
            elif in_s[i] >= np.quantile(in_s, 0.7) and in_s[i] > out_s[i]:
                layer[i] = "L5"
                cell_type[i] = "motor"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=np.asarray(names),
        sign=sign,
        layer=layer,
        cell_type=cell_type,
        names=np.asarray(names),
    )
    meta = {
        "source": "Verasztó2025 Platynereis full_connectome_adjacency_matrix.csv (JekelyLab GitHub)",
        "biology": "Whole-body annelid larva; MB homologs; sensory–inter–motor; ciliary/muscle effectors",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
