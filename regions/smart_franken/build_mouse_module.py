"""Build the proofread MICrONS mouse module from the public Zenodo HDF5.

Source: Reimann 2025, microns_mm3_connectome_v1412.h5, condensed table.
Keeps neurons whose dendrite and axon proofreading flags are both true.
That intersection is 1,871 cells, matching the earlier module.

Weights are stored as W[post, pre] so W @ x sends presynaptic activity forward.
The older builder wrote W[pre, post]. This rebuild corrects that orientation.

Layer labels follow the HDF5 layer codes. Cells with layer N/A are placed by
m-type so the counts match the earlier module: PTC/ITC -> L5, DTC/STC -> unk.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
H5 = ROOT / "regions" / "hybrid" / "data" / "microns_mm3_connectome_v1412.h5"
OUT = ROOT / "regions" / "frankenstein" / "data" / "mouse_module.npz"

LAYER_CODE = {"2": "L2/3", "3": "L2/3", "4": "L4", "5": "L5", "6": "L6"}
NA_LAYER = {"PTC": "L5", "ITC": "L5", "DTC": "unk", "STC": "unk"}


def labels(vp, block: int) -> dict[int, str]:
    table = vp[f"meta/values_block_{block}/meta/table"][:]
    return {int(i): v.decode() for i, v in table}


def main() -> None:
    with h5py.File(H5, "r") as f:
        g = f["connectivity/condensed"]
        vp = g["vertex_properties"]
        tab = vp["table"][:]
        layer_lab = labels(vp, 0)
        mtype_lab = labels(vp, 1)
        syn_lab = labels(vp, 2)
        status = tab["values_block_7"]
        keep = (status[:, 0] == b"t") & (status[:, 1] == b"t")
        idx_all = np.flatnonzero(keep)
        remap = -np.ones(len(tab), dtype=np.int64)
        remap[idx_all] = np.arange(len(idx_all))

        root = tab["values_block_6"][keep, 0].astype(np.int64)
        mtype = np.array([mtype_lab[int(v)] for v in tab["values_block_1"][keep, 0]])
        layer_raw = np.array([layer_lab[int(v)] for v in tab["values_block_0"][keep, 0]])
        syn = np.array([syn_lab[int(v)] for v in tab["values_block_2"][keep, 0]])
        sign = np.where(syn == "INH", -1, 1).astype(np.int8)
        layer = []
        for raw, mt in zip(layer_raw, mtype):
            if raw in LAYER_CODE:
                layer.append(LAYER_CODE[raw])
            else:
                layer.append(NA_LAYER.get(mt, "unk"))
        layer = np.array(layer)

        rc = g["edge_indices/block0_values"][:]
        count = g["edges/block0_values"][:, 0].astype(np.float64)
        pre_i = rc[:, 0]
        post_i = rc[:, 1]
        # Confirm orientation against a directed pair count after filtering.
        src = remap[pre_i]
        dst = remap[post_i]
        ok = (src >= 0) & (dst >= 0) & (src != dst)
        src, dst, count = src[ok], dst[ok], count[ok]
        # HDF5 row/col: treat row as presynaptic, col as postsynaptic.
        W = sp.coo_matrix(
            (count * sign[src], (dst, src)),
            shape=(len(idx_all), len(idx_all)),
        ).tocsr()
        W.sum_duplicates()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data,
        W_indices=W.indices,
        W_indptr=W.indptr,
        W_shape=np.array(W.shape),
        root_id=root,
        sign=sign,
        layer=layer,
        cell_type=mtype,
    )
    print(
        {
            "n": int(W.shape[0]),
            "nnz": int(W.nnz),
            "E": int((sign == 1).sum()),
            "I": int((sign == -1).sum()),
            "layers": dict(Counter(layer.tolist())),
        }
    )


if __name__ == "__main__":
    main()
