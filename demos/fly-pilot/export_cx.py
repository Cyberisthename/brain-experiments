"""Export the FlyWire v783 central-complex subgraph used by flybrain_reservoir.py.

Reads local copies of:
  Connectivity_783.parquet  (Shiu et al. 2024 model release)
  ann.tsv                   (FlyWire neuron annotations, cell_class == CX)

Writes demos/fly-pilot/cx.bin — signed synapse counts, scaled to spectral radius 0.95.
Does not commit the raw downloads.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import eigs

HERE = Path(__file__).resolve().parent
RHO = 0.95
LEAK = 0.5


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--connectivity", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--out", default=str(HERE / "cx.bin"))
    args = p.parse_args()

    ann = pd.read_csv(
        args.annotations,
        sep="\t",
        low_memory=False,
        usecols=["root_id", "cell_class", "cell_type", "side"],
    )
    ids = np.array(sorted(set(ann.root_id[ann.cell_class == "CX"])))
    table = pd.read_parquet(
        args.connectivity,
        columns=["Presynaptic_ID", "Postsynaptic_ID", "Excitatory x Connectivity"],
    )
    table = table[table.Presynaptic_ID.isin(ids) & table.Postsynaptic_ID.isin(ids)]
    index = {int(r): i for i, r in enumerate(ids)}
    pre = table.Presynaptic_ID.map(index).to_numpy(np.int32)
    post = table.Postsynaptic_ID.map(index).to_numpy(np.int32)
    weight = table["Excitatory x Connectivity"].to_numpy(np.float64)
    n = len(ids)
    W = sp.csr_matrix((weight, (post, pre)), shape=(n, n))
    radius = float(abs(eigs(W, k=1, which="LM", return_eigenvectors=False, maxiter=5000, tol=1e-6)[0]))
    scale = RHO / radius
    weight = (weight * scale).astype(np.float32)

    meta = (
        ann[ann.root_id.isin(ids)]
        .drop_duplicates("root_id")
        .set_index("root_id")
        .loc[ids]
    )
    types = [str(t) if pd.notna(t) else "" for t in meta.cell_type.tolist()]
    sides = [str(s) if pd.notna(s) else "" for s in meta.side.tolist()]
    meta_bytes = json.dumps(
        {
            "source": "FlyWire v783 CX, Shiu Connectivity_783 + flywire annotations",
            "n": n,
            "edges": int(len(pre)),
            "rho": RHO,
            "leak": LEAK,
            "spectral_radius_raw": radius,
            "types": types,
            "sides": sides,
        },
        separators=(",", ":"),
    ).encode("utf-8")

    out = Path(args.out)
    with out.open("wb") as f:
        f.write(b"FLYCX001")
        f.write(struct.pack("<II", n, len(pre)))
        f.write(struct.pack("<ff", LEAK, RHO))
        f.write(pre.astype("<u2").tobytes())
        f.write(post.astype("<u2").tobytes())
        f.write(weight.astype("<f4").tobytes())
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
    print(f"wrote {out} n={n} edges={len(pre)} radius={radius:.3f} bytes={out.stat().st_size}")


if __name__ == "__main__":
    main()
