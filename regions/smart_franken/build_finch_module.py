"""Build a zebra finch Area X module from the public SyConn j0251 arrays.

Locals: MSN / GPe / GPi / STN / TAN / LTS / INT* with axon and dendrite length
and cell-type certainty cuts matching the earlier finch experiment. Afferents:
top HVC / LMAN / DA axons by synapse size onto those locals. Then subsample to
about 2000 neurons for the Frankenstein graft.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(r"C:\Users\Docker\AppData\Local\Temp\franken-extra")
MAP = RAW / "celltype_mapping.txt"
SYN = RAW / "j0251_synapses.npy"
NEU = RAW / "j0251_neurons.npy"
OUT_FULL = ROOT / "regions" / "finch" / "data" / "areax_module.npz"
OUT = ROOT / "regions" / "frankenstein" / "data" / "finch_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "finch_module_meta.json"

LOCAL_TYPES = {"MSN", "GPe", "GPi", "STN", "TAN", "LTS", "INT1", "INT2", "INT3", "INT4"}
KEEP_ALL = {"HVC", "LMAN", "DA", "GPe", "GPi", "STN", "INT1", "INT2", "INT3", "INT4", "TAN", "LTS"}
GABA = {"MSN", "GPe", "GPi", "INT1", "INT2", "INT3", "INT4", "LTS"}
EXC = {"HVC", "LMAN", "STN", "TAN", "DA"}


def load_map() -> dict[int, str]:
    out = {}
    for line in MAP.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[int(k.strip())] = v.strip()
    return out


def main() -> None:
    ctype = load_map()
    name_to_id = {v: k for k, v in ctype.items()}
    neu = np.load(NEU, mmap_mode="r")
    syn = np.load(SYN, mmap_mode="r")

    local_ids = []
    for t in LOCAL_TYPES:
        tid = name_to_id[t]
        mask = neu["cell_type"] == tid
        axon = neu["skel_length_axon"]
        dend = neu["skel_length_dendrite"]
        cert = neu["celltype_certainty"]
        if t in {"GPe", "TAN", "LTS"}:
            keep = mask & (axon >= 100) & (dend >= 100) & (cert >= 0.6)
        else:
            keep = mask & (axon >= 200) & (dend >= 200) & (cert >= 0.7)
        local_ids.append(neu["id"][keep])
    locals_arr = np.unique(np.concatenate(local_ids))
    local_set = set(int(x) for x in locals_arr)

    # Afferents by total synapse size onto locals.
    aff_budget = {"HVC": 300, "LMAN": 150, "DA": 150}
    aff_ids = []
    for t, budget in aff_budget.items():
        tid = name_to_id[t]
        # Filter synapses with mmap scans in chunks.
        totals: dict[int, float] = {}
        chunk = 2_000_000
        for start in range(0, len(syn), chunk):
            part = syn[start:start + chunk]
            m = (part["pre_celltype"] == tid) & (part["prob"] >= 0.6)
            if not m.any():
                continue
            part = part[m]
            for pre, post, size in zip(part["pre_id"], part["post_id"], part["size"]):
                if int(post) in local_set:
                    totals[int(pre)] = totals.get(int(pre), 0.0) + float(size)
        ranked = sorted(((s, p) for p, s in totals.items() if s >= 0.5), reverse=True)
        aff_ids.extend([p for _, p in ranked[:budget]])
    neurons = np.unique(np.concatenate([locals_arr, np.asarray(aff_ids, dtype=np.uint64)]))
    idx = {int(n): i for i, n in enumerate(neurons)}

    # Aggregate edges among chosen neurons.
    agg: dict[tuple[int, int], float] = {}
    chunk = 2_000_000
    for start in range(0, len(syn), chunk):
        part = syn[start:start + chunk]
        m = part["prob"] >= 0.6
        part = part[m]
        for pre, post, size, pct in zip(part["pre_id"], part["post_id"], part["size"], part["pre_celltype"]):
            a, b = int(pre), int(post)
            if a not in idx or b not in idx or a == b:
                continue
            tname = ctype[int(pct)]
            sign = -1.0 if tname in GABA else 1.0 if tname in EXC else 1.0
            key = (idx[a], idx[b])
            agg[key] = agg.get(key, 0.0) + float(size) * sign

    rows, cols, data = [], [], []
    for (pre_i, post_i), w in agg.items():
        rows.append(post_i)
        cols.append(pre_i)
        data.append(w)
    W = sp.coo_matrix((data, (rows, cols)), shape=(len(neurons), len(neurons))).tocsr()
    W.sum_duplicates()

    # Neuron metadata for the selected set.
    neu_id_to_row = {int(i): r for r, i in enumerate(neu["id"])}
    cell_type = []
    sign = []
    layer = []
    for n in neurons:
        row = neu_id_to_row[int(n)]
        tname = ctype[int(neu["cell_type"][row])]
        cell_type.append(tname)
        sign.append(-1 if tname in GABA else 1)
        if tname in {"HVC", "LMAN", "DA"}:
            layer.append("L5")
        elif tname in {"MSN", "STN", "TAN", "LTS"} or tname.startswith("INT"):
            layer.append("L4")
        else:
            layer.append("L2/3")
    cell_type = np.array(cell_type)
    sign = np.array(sign, dtype=np.int8)
    layer = np.array(layer)

    OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_FULL,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=neurons.astype(np.int64),
        neuron_id=neurons.astype(np.int64),
        sign=sign,
        layer=layer,
        cell_type=cell_type,
    )

    # Stratified subsample ~2000 for the graft.
    g = np.random.default_rng(42)
    chosen = []
    for t, c in Counter(cell_type.tolist()).items():
        idx_t = np.where(cell_type == t)[0]
        if t in KEEP_ALL or c <= 80:
            chosen.append(idx_t)
    chosen = np.concatenate(chosen) if chosen else np.array([], dtype=int)
    remaining = max(0, 2000 - len(chosen))
    pool = np.where(~np.isin(np.arange(len(cell_type)), chosen) & (cell_type == "MSN"))[0]
    if remaining and len(pool):
        chosen = np.concatenate([chosen, g.choice(pool, size=min(remaining, len(pool)), replace=False)])
    chosen = np.sort(np.unique(chosen.astype(int)))
    if len(chosen) > 2000:
        msn = chosen[cell_type[chosen] == "MSN"]
        other = chosen[cell_type[chosen] != "MSN"]
        need = max(0, 2000 - len(other))
        chosen = np.sort(np.concatenate([other, g.choice(msn, size=need, replace=False)]))
    Wsub = W[chosen][:, chosen].tocsr()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=Wsub.data.astype(np.float64),
        W_indices=Wsub.indices.astype(np.int32),
        W_indptr=Wsub.indptr.astype(np.int32),
        W_shape=np.array(Wsub.shape, dtype=np.int64),
        root_id=neurons[chosen].astype(np.int64),
        sign=sign[chosen],
        layer=layer[chosen],
        cell_type=cell_type[chosen],
    )
    meta = {
        "source": "SyConn j0251 Area X v8",
        "full_N": int(W.shape[0]),
        "full_nnz": int(W.nnz),
        "N": int(Wsub.shape[0]),
        "nnz": int(Wsub.nnz),
        "type_counts": dict(Counter(cell_type[chosen].tolist())),
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
