"""Copy the human module into the Frankenstein data folder, transposed to W[post, pre].

build_human_module.py stores W[pre, post]. The reservoir step is W @ x, so the
graft needs W[post, pre].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "regions" / "hybrid_human" / "data" / "human_module.npz"
OUT = ROOT / "regions" / "frankenstein" / "data" / "human_module.npz"


def main() -> None:
    z = np.load(SRC, allow_pickle=True)
    W = sp.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]), shape=tuple(z["W_shape"]))
    W = W.T.tocsr()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data,
        W_indices=W.indices,
        W_indptr=W.indptr,
        W_shape=np.array(W.shape),
        root_id=z["root_id"],
        sign=z["sign"],
        layer=z["layer"],
        cell_type=z["cell_type"],
    )
    print(f"human N={W.shape[0]} nnz={W.nnz} -> {OUT}")


if __name__ == "__main__":
    main()
