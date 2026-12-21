"""Build mouse retina IPL contactome (Helmstaedter et al. 2013).

Biology: inner plexiform layer of mouse retina — bipolar → amacrine → RGC
pathway that turns photoreceptor signals into spike codes. Contact area
(µm²) is used as edge weight; we keep the densest ~1000 cells for the graft.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-animals\mouse_retina.csv")
OUT = ROOT / "regions" / "frankenstein" / "data" / "retina_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "retina_module_meta.json"
KEEP = 1000


def main() -> None:
    edge_w: dict[tuple[int, int], float] = defaultdict(float)
    deg: dict[int, float] = defaultdict(float)
    with RAW.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            a, b, w = int(float(parts[0])), int(float(parts[1])), float(parts[2])
            if a == b or w <= 0:
                continue
            # Undirected contacts → directed both ways with half weight so CSR
            # reservoirs see mutual coupling.
            edge_w[(a, b)] += 0.5 * w
            edge_w[(b, a)] += 0.5 * w
            deg[a] += w
            deg[b] += w

    ranked = sorted(deg, key=deg.get, reverse=True)
    keep_ids = ranked[: min(KEEP, len(ranked))]
    keep = set(keep_ids)
    ix = {n: i for i, n in enumerate(keep_ids)}
    rows, cols, data = [], [], []
    for (a, b), w in edge_w.items():
        if a in keep and b in keep:
            rows.append(ix[b])
            cols.append(ix[a])
            data.append(w)
    W = sp.csr_matrix((data, (rows, cols)), shape=(len(keep_ids), len(keep_ids)))
    W.sum_duplicates()

    n = W.shape[0]
    # Proxy layers: high out-strength ≈ bipolar-like drive (L4), high in-only
    # sinks ≈ RGC-like readout (L5), middle = amacrine-like.
    out_s = np.asarray(W.sum(axis=0)).ravel()
    in_s = np.asarray(W.sum(axis=1)).ravel()
    layer = np.array(["L2/3"] * n, dtype="<U4")
    cell_type = np.array(["amacrine"] * n, dtype="<U8")
    sign = np.ones(n, dtype=np.int8)
    # Top quartile out → L4; top quartile in/out ratio sinks → L5.
    out_hi = np.quantile(out_s, 0.75) if n else 0
    out_lo = np.quantile(out_s, 0.25) if n else 0
    for i in range(n):
        if out_s[i] >= out_hi:
            layer[i] = "L4"
            cell_type[i] = "bipolar"
        elif out_s[i] <= out_lo:
            layer[i] = "L5"
            cell_type[i] = "rgc"
        else:
            # Many amacrines are inhibitory.
            sign[i] = -1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=np.asarray(keep_ids, dtype=np.int64),
        sign=sign,
        layer=layer,
        cell_type=cell_type,
        names=np.asarray([str(x) for x in keep_ids]),
    )
    meta = {
        "source": "Helmstaedter2013 mouse retina via ChrisWLynn/Heavy_tailed_connectivity",
        "biology": "Mouse IPL contactome; bipolar/amacrine/RGC visual pathway",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
        "kept_top_degree": KEEP,
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
