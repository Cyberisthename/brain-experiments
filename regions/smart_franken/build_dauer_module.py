"""Build C. elegans dauer-stage connectome (Yim / Choe / Bae 2024 via OpenWorm).

Dauer biology: stress-resistant diapause larva with a remodeled nerve ring,
altered amphid sensory wiring, and survival-oriented (not reproductive)
circuit priorities vs adult hermaphrodite.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from cect.readers.Yim2024DataReader import get_instance

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "regions" / "frankenstein" / "data" / "dauer_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "dauer_module_meta.json"

SENSORY = {
    "ASEL", "ASER", "AWCL", "AWCR", "ASGL", "ASGR", "AFDL", "AFDR", "ASHL", "ASHR",
    "ADLL", "ADLR", "ASKL", "ASKR", "ALML", "ALMR", "PLML", "PLMR",
    "OLQDL", "OLQDR", "OLQVL", "OLQVR", "CEPDL", "CEPDR", "CEPVL", "CEPVR",
    "IL1DL", "IL1DR", "IL1L", "IL1R", "IL1VL", "IL1VR",
    "IL2DL", "IL2DR", "IL2L", "IL2R", "IL2VL", "IL2VR",
    "URXL", "URXR", "URADL", "URADR", "BAGL", "BAGR",
}
COMMAND = {
    "AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR", "AVEL", "AVER",
    "PVCL", "PVCR", "DVA", "DVB", "RIBL", "RIBR", "RID", "RIML", "RIMR",
    "RMED", "RMEV", "RMEL", "RMER",
}


def _stem(n: str) -> str:
    return n[:-1] if n[-1] in "LR" and len(n) > 2 else n


def main() -> None:
    inst = get_instance(from_cache=False)
    cells, conns = inst.read_data()
    edge_w: dict[tuple[str, str], float] = defaultdict(float)
    for c in conns:
        pre, post = str(c.pre_cell).strip(), str(c.post_cell).strip()
        if not pre or not post or pre == post:
            continue
        edge_w[(pre, post)] += float(c.number)
    names = sorted({a for e in edge_w for a in e})
    ix = {n: i for i, n in enumerate(names)}
    rows, cols, data = [], [], []
    for (pre, post), w in edge_w.items():
        rows.append(ix[post])
        cols.append(ix[pre])
        data.append(w)
    W = sp.csr_matrix((data, (rows, cols)), shape=(len(names), len(names)))
    W.sum_duplicates()

    layer = np.array(["L2/3"] * len(names), dtype="<U4")
    cell_type = np.array(["inter"] * len(names), dtype="<U8")
    sign = np.ones(len(names), dtype=np.int8)
    sens_stems = {_stem(s) for s in SENSORY}
    cmd_stems = {_stem(s) for s in COMMAND}
    for i, n in enumerate(names):
        st = _stem(n)
        if n in SENSORY or st in sens_stems:
            layer[i] = "L4"
            cell_type[i] = "sensory"
        elif n in COMMAND or st in cmd_stems:
            layer[i] = "L5"
            cell_type[i] = "command"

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
        "source": "Yim2024 dauer via OpenWorm cect / Nat Commun SI",
        "biology": "Dauer diapause nerve ring; remodeled amphid/survival circuits",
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
