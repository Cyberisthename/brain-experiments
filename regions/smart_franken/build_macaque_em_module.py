"""Build a macaque L2/3 S1 module from the public Loomba connectome.

Nodes are agglomerates at mapping 80 with enough synapses to be useful.
Most agglomerates in the file are small fragments, so the module keeps the
highest-degree cells.

Sign is a synapse-type proxy, not a measured transmitter:
  spine-head majority on outgoing synapses -> excitatory
  dendritic-shaft or soma majority -> inhibitory
The graft uses those signs for the reservoir weights.

Source queries stay outside git. This script writes the local npz module.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
SYN = Path(r"C:\Users\Docker\AppData\Local\Temp\macaque\s1_synapses.parquet")
OUT = ROOT / "regions" / "frankenstein" / "data" / "macaque_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "macaque_module_meta.json"
KEEP = 3200
MIN_DEGREE = 20


def main() -> None:
    syn = pd.read_parquet(SYN)
    syn = syn[(syn.src != 0) & (syn.dst != 0) & (syn.src != syn.dst)].copy()
    deg = pd.concat([syn.src, syn.dst]).value_counts()
    eligible = deg[deg >= MIN_DEGREE]
    ids = np.array(sorted(eligible.sort_values(ascending=False).head(KEEP).index.astype(np.int64)))
    index = {int(i): n for n, i in enumerate(ids)}
    keep = syn.src.isin(index) & syn.dst.isin(index)
    syn = syn.loc[keep]

    weight: dict[tuple[int, int], float] = {}
    votes = {int(i): [0, 0, 0] for i in ids}  # shaft, spine, soma
    for src, dst, typ in zip(syn.src.to_numpy(), syn.dst.to_numpy(), syn.type.to_numpy()):
        key = (index[int(dst)], index[int(src)])
        weight[key] = weight.get(key, 0.0) + 1.0
        if 0 <= int(typ) <= 2:
            votes[int(src)][int(typ)] += 1

    sign = np.ones(len(ids), dtype=np.int8)
    layer = np.array(["L2/3"] * len(ids), dtype="<U4")
    cell_type = np.array(["unk"] * len(ids), dtype="<U16")
    for i, node in enumerate(ids):
        shaft, spine, soma = votes[int(node)]
        if spine > shaft + soma and spine >= 3:
            sign[i] = 1
            cell_type[i] = "spine_exc"
            layer[i] = "L4"
        elif (shaft + soma) > spine and (shaft + soma) >= 3:
            sign[i] = -1
            cell_type[i] = "shaft_inh"
            layer[i] = "L5"
        else:
            sign[i] = 1
            cell_type[i] = "unsigned"

    rows, cols, data = [], [], []
    for (post, pre), ww in weight.items():
        rows.append(post)
        cols.append(pre)
        data.append(ww * float(sign[pre]))
    W = sp.coo_matrix((data, (rows, cols)), shape=(len(ids), len(ids))).tocsr()
    W.sum_duplicates()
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
        "source": "Loomba 2022 macaque L2/3 S1 WebKnossos connectome, mapping agglomerate_view_80",
        "biology": "Macaque primary somatosensory cortex, layer 2/3 patch",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "synapses_kept": int(len(syn)),
        "min_degree": MIN_DEGREE,
        "E": int((sign == 1).sum()),
        "I": int((sign == -1).sum()),
        "labels": {k: int((cell_type == k).sum()) for k in sorted(set(cell_type.tolist()))},
        "sign_note": "Spine-head vs shaft/soma majority is a cortical proxy, not a transmitter stain.",
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
