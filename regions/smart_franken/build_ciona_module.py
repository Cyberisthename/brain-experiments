"""Build Ciona intestinalis tadpole CNS module (Ryan et al. 2016 via Netzschleuder).

Chordate sibling of vertebrates: ~177 CNS neurons + accessory cells. Biology
hook: left–right brain asymmetry (right ocellus / left coronets), swimming
motor chain MN1–MN5, and axo-axonal synapses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-animals\ciona")
OUT = ROOT / "regions" / "frankenstein" / "data" / "ciona_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "ciona_module_meta.json"

SENSORY_PREFIX = (
    "pns", "pr", "pra", "prb", "prc", "prd", "pre", "prf", "prg",
    "ATEN", "Ant", "coronet", "lens", "pna", "pnb", "pnc", "pnf", "pnh", "pnu", "pnx",
)
MOTOR_PREFIX = ("MN", "midtail", "Em", "ddN", "NeckN", "mul", "mur")


def _is_pref(name: str, prefs: tuple[str, ...]) -> bool:
    return any(name.startswith(p) for p in prefs)


def main() -> None:
    nodes = pd.read_csv(RAW / "nodes.csv")
    edges = pd.read_csv(RAW / "edges.csv")
    nodes.columns = [c.strip().lstrip("# ") for c in nodes.columns]
    edges.columns = [c.strip().lstrip("# ") for c in edges.columns]
    names = nodes["name"].astype(str).str.strip().to_numpy()
    n = len(names)
    # Drop non-neuronal sinks that only receive (basement membrane).
    keep = np.array([nm not in {"bm", "bm-noto"} for nm in names])
    idx_map = {i: int(np.cumsum(keep)[i] - 1) for i in range(n) if keep[i]}
    names_k = names[keep]
    nk = len(names_k)

    src = edges["source"].astype(int).to_numpy()
    tgt = edges["target"].astype(int).to_numpy()
    w = edges["depth"].astype(float).to_numpy()
    rows, cols, data = [], [], []
    for s, t, ww in zip(src, tgt, w):
        if s not in idx_map or t not in idx_map or s == t or ww <= 0:
            continue
        rows.append(idx_map[t])  # post, pre convention
        cols.append(idx_map[s])
        data.append(ww)
    W = sp.csr_matrix((data, (rows, cols)), shape=(nk, nk))
    W.sum_duplicates()

    layer = np.array(["L2/3"] * nk, dtype="<U4")
    cell_type = np.array(["inter"] * nk, dtype="<U8")
    sign = np.ones(nk, dtype=np.int8)
    for i, nm in enumerate(names_k):
        if _is_pref(nm, SENSORY_PREFIX) or nm in {"pna", "pnb", "pnc", "pnf", "pnh", "pnu", "pnx"}:
            layer[i] = "L4"
            cell_type[i] = "sensory"
        elif _is_pref(nm, MOTOR_PREFIX):
            layer[i] = "L5"
            cell_type[i] = "motor"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=names_k,
        sign=sign,
        layer=layer,
        cell_type=cell_type,
        names=names_k,
    )
    meta = {
        "source": "Ryan2016 Ciona via Netzschleuder cintestinalis.csv.zip",
        "biology": "Ascidian tadpole CNS; chordate sibling; LR asymmetry; swim motor chain",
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
