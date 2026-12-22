"""Build Cook 2019 adult hermaphrodite worm module for the Frankenstein graft."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "regions" / "celegans"))
import build_graphs as BG  # noqa: E402

OUT = ROOT / "regions" / "frankenstein" / "data" / "worm_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "worm_module_meta.json"

SENSORY = {
    "ASEL", "ASER", "AWCL", "AWCR", "ASGL", "ASGR", "AFDL", "AFDR", "ASHL", "ASHR",
    "ADLL", "ADLR", "ASKL", "ASKR", "ALML", "ALMR", "PLML", "PLMR", "FLPL", "FLPR",
    "OLQDL", "OLQDR", "OLQVL", "OLQVR", "IL1DL", "IL1DR", "IL1L", "IL1R", "IL1VL", "IL1VR",
    "IL2DL", "IL2DR", "IL2L", "IL2R", "IL2VL", "IL2VR", "CEPDL", "CEPDR", "CEPVL", "CEPVR",
}
COMMAND = {
    "AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR", "AVEL", "AVER", "AVJL", "AVJR",
    "AVKL", "AVKR", "PVCL", "PVCR", "PVNL", "PVNR", "PVDL", "PVDR", "PVPL", "PVPR",
    "DVA", "DVB", "DVC", "RIBL", "RIBR", "RID", "RIML", "RIMR", "RMED", "RMEV", "RMEL", "RMER",
}


def main() -> None:
    info = BG.load_cook_edgelist_herm()
    z = np.load(ROOT / "regions" / "celegans" / "data" / "COOK_H.npz", allow_pickle=True)
    W = sp.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]), shape=tuple(z["W_shape"]))
    names = np.asarray(z["names"]).astype(str)
    sign = z["sign"].astype(np.int8)
    layer = np.array(["L2/3"] * len(names), dtype="<U4")
    cell_type = np.array(["inter"] * len(names), dtype="<U8")
    sens_stems = {s[:-1] if s[-1] in "LR" else s for s in SENSORY}
    cmd_stems = {s[:-1] if s[-1] in "LR" else s for s in COMMAND}
    for i, n in enumerate(names):
        stem = n[:-1] if n[-1] in "LR" and len(n) > 2 else n
        if n in SENSORY or stem in sens_stems:
            layer[i] = "L4"
            cell_type[i] = "sensory"
        elif n in COMMAND or stem in cmd_stems:
            layer[i] = "L5"
            cell_type[i] = "command"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=names,
        sign=sign,
        layer=layer,
        cell_type=cell_type,
        names=names,
    )
    meta = {
        "source": "Cook2019 herm_full_edgelist.csv",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
        "cook_info": info,
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
