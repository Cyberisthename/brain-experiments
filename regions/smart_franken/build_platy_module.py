"""Build Platynereis dumerilii visual sensory–motor circuit (Randel et al. 2014).

Marine annelid larva. Biology: phototaxis / visual navigation circuit feeding
a ciliary and muscle motor map; mushroom-body homologs exist in the full
whole-body connectome (Verasztó 2025) but that dump is R tbl_graph-only here,
so this module uses the published sensory–motor edge list.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-animals\platy_sm.csv")
OUT = ROOT / "regions" / "frankenstein" / "data" / "platy_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "platy_module_meta.json"


def main() -> None:
    edge_w: dict[tuple[int, int], float] = defaultdict(float)
    nodes: set[int] = set()
    with RAW.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            pre, post, w = int(float(parts[0])), int(float(parts[1])), float(parts[2])
            if pre == post or w <= 0:
                continue
            edge_w[(pre, post)] += w
            nodes.add(pre)
            nodes.add(post)
    names = sorted(nodes)
    ix = {n: i for i, n in enumerate(names)}
    rows, cols, data = [], [], []
    for (pre, post), w in edge_w.items():
        rows.append(ix[post])
        cols.append(ix[pre])
        data.append(w)
    W = sp.csr_matrix((data, (rows, cols)), shape=(len(names), len(names)))
    W.sum_duplicates()

    n = W.shape[0]
    out_s = np.asarray(W.sum(axis=0)).ravel()
    in_s = np.asarray(W.sum(axis=1)).ravel()
    layer = np.array(["L2/3"] * n, dtype="<U4")
    cell_type = np.array(["inter"] * n, dtype="<U8")
    sign = np.ones(n, dtype=np.int8)
    if n:
        out_cut = np.quantile(out_s, 0.7)
        in_cut = np.quantile(in_s, 0.7)
        for i in range(n):
            if out_s[i] >= out_cut and out_s[i] >= in_s[i]:
                layer[i] = "L4"
                cell_type[i] = "sensory"
            elif in_s[i] >= in_cut and in_s[i] > out_s[i]:
                layer[i] = "L5"
                cell_type[i] = "motor"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=np.asarray(names, dtype=np.int64),
        sign=sign,
        layer=layer,
        cell_type=cell_type,
        names=np.asarray([str(x) for x in names]),
    )
    meta = {
        "source": "Randel2014 Platynereis sensory-motor via ChrisWLynn/Heavy_tailed_connectivity",
        "biology": "Marine annelid larva visual navigation; ciliary/muscle phototaxis circuit",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
        "note": "Full Verasztó2025 whole-body graph is R tbl_graph; not parsed here",
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
