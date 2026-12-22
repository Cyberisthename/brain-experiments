"""Build Witvliet 2021 L1 larva C. elegans module (worm 1).

Biology: first-larval-stage hermaphrodite nervous system — fewer synapses than
adult, same cell identities, developmental wiring still assembling.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "regions" / "celegans"))
import build_graphs as BG  # noqa: E402

RAW_SRC = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-animals\witvliet")
RAW_DST = ROOT / "regions" / "celegans" / "data" / "raw"
OUT = ROOT / "regions" / "frankenstein" / "data" / "wit_l1_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "wit_l1_module_meta.json"

SENSORY = {
    "ASEL", "ASER", "AWCL", "AWCR", "ASGL", "ASGR", "AFDL", "AFDR", "ASHL", "ASHR",
    "ADLL", "ADLR", "ASKL", "ASKR", "ALML", "ALMR", "PLML", "PLMR",
    "OLQDL", "OLQDR", "OLQVL", "OLQVR", "CEPDL", "CEPDR", "CEPVL", "CEPVR",
}
COMMAND = {
    "AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR", "AVEL", "AVER",
    "PVCL", "PVCR", "DVA", "DVB", "RIBL", "RIBR", "RID", "RIML", "RIMR",
}


def main() -> None:
    RAW_DST.mkdir(parents=True, exist_ok=True)
    src = RAW_SRC / "witvliet_2020_1_L1.xlsx"
    dst = RAW_DST / "witvliet_2020_1_L1.xlsx"
    if src.exists():
        shutil.copy2(src, dst)
    info = BG.load_witvliet("W1", "witvliet_2020_1_L1.xlsx", "L1", 1, "herm")
    z = np.load(ROOT / "regions" / "celegans" / "data" / "W1.npz", allow_pickle=True)
    W = sp.csr_matrix((z["W_data"], z["W_indices"], z["W_indptr"]), shape=tuple(z["W_shape"]))
    names = np.asarray(z["names"]).astype(str)
    sign = z["sign"].astype(np.int8)
    layer = np.array(["L2/3"] * len(names), dtype="<U4")
    cell_type = np.array(["inter"] * len(names), dtype="<U8")
    for i, n in enumerate(names):
        stem = n[:-1] if n[-1] in "LR" and len(n) > 2 else n
        if n in SENSORY or stem in {s[:-1] if s[-1] in "LR" else s for s in SENSORY}:
            layer[i] = "L4"
            cell_type[i] = "sensory"
        elif n in COMMAND or stem in {s[:-1] if s[-1] in "LR" else s for s in COMMAND}:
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
        "source": "Witvliet2021 worm1 L1 via wormwiring.org",
        "biology": "C. elegans L1 larva; developmental wiring before adult synapse load",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
        "witvliet_info": info,
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
