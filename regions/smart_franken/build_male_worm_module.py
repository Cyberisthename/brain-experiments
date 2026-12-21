"""Build Cook 2019 adult male C. elegans module via OpenWorm ConnectomeToolbox.

Male-specific biology: mating circuits in the tail (rays, spicules, HOA/HOB),
extra sex-shared neurons remodeled vs hermaphrodite, and a larger whole-animal
graph (~380 neurons after muscle filter).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from cect.readers.Cook2019MaleReader import get_instance

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "regions" / "frankenstein" / "data" / "male_worm_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "male_worm_module_meta.json"

SENSORY = {
    "ASEL", "ASER", "AWCL", "AWCR", "ASGL", "ASGR", "AFDL", "AFDR", "ASHL", "ASHR",
    "ADLL", "ADLR", "ASKL", "ASKR", "ALML", "ALMR", "PLML", "PLMR", "FLPL", "FLPR",
    "OLQDL", "OLQDR", "OLQVL", "OLQVR", "CEPDL", "CEPDR", "CEPVL", "CEPVR",
    "CEMDL", "CEMDR", "CEMVL", "CEMVR", "HOA", "HOB", "PCA", "PCB", "PCC",
    "R1A", "R1B", "R2A", "R2B", "R3A", "R3B", "R4A", "R4B", "R5A", "R5B",
    "R6A", "R6B", "R7A", "R7B", "R8A", "R8B", "R9A", "R9B",
}
COMMAND = {
    "AVAL", "AVAR", "AVBL", "AVBR", "AVDL", "AVDR", "AVEL", "AVER", "AVJL", "AVJR",
    "PVCL", "PVCR", "PVNL", "PVNR", "DVA", "DVB", "DVC", "RIBL", "RIBR", "RID",
    "RIML", "RIMR", "RMED", "RMEV", "RMEL", "RMER", "EF1", "EF2", "EF3", "EF4",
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
        if n in SENSORY or st in sens_stems or n.startswith("R") and n[-1] in "AB":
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
        "source": "Cook2019 male via OpenWorm cect SI5 corrected July 2020",
        "biology": "Adult male whole-animal; mating rays/HOA/HOB; sex-shared remodeled circuits",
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
