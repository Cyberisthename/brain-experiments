"""Build a Fish1 zebrafish rhombomere-3 module from public tables plus labels.

More than a raw edge list:
  somas carry MECE atlas region IDs (rhombomere 3 = hindbrain motion-integrator
  territory) and stable lore IDs.
  CLEM labels mark vglut2a excitatory and gad1b inhibitory cells.
  Synapse rows carry E/I type, classifier confidence, bounding-box size, and
  local MECE IDs.
  Per-neuron Bayesian polarity fills cells with no CLEM label.
  The HMI reconstruction spreadsheet adds neurotransmitter and cell-class
  labels for the proofread integrator neurons that overlap this cut.

Wiring uses the frozen public agg241003 synapse dump. Live CAVE access is
checked separately and is not required to rebuild this module.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "regions" / "frankenstein" / "data" / "fish_module.npz"
META = ROOT / "regions" / "smart_franken" / "data" / "fish_module_meta.json"

# MECE0 Hindbrain = 6, MECE1 Rhombomere 3 = 25 on the 231218 atlas ids.
RHOMBOMERE3_MECE0 = 6
RHOMBOMERE3_MECE1 = 25
MIN_CONFIDENCE = 0.5


def _hmi_labels(path: Path | None) -> dict[int, dict]:
    if path is None or not path.exists():
        return {}
    df = pd.read_excel(path)
    out = {}
    for _, row in df.iterrows():
        try:
            lore = int(row["Cell ID"])
        except (TypeError, ValueError):
            continue
        levels = row.get("network_level")
        if isinstance(levels, str):
            try:
                levels = ast.literal_eval(levels)
            except (ValueError, SyntaxError):
                levels = []
        if not isinstance(levels, (list, tuple)):
            levels = []
        out[lore] = {
            "nt": str(row.get("final_neurotransmitter_ID") or ""),
            "classifier": str(row.get("classifier") or ""),
            "levels": [str(x) for x in levels],
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--somas", required=True)
    p.add_argument("--synapses", required=True, help="Directory of synapses_axde parquet shards")
    p.add_argument("--ei", required=True, help="Directory of ei_per_neuron parquet shards")
    p.add_argument("--clem", required=True)
    p.add_argument("--hmi", default="")
    args = p.parse_args()

    somas = pd.read_parquet(args.somas)
    cut = somas[
        (somas["mece0"] == RHOMBOMERE3_MECE0)
        & (somas["mece1"] == RHOMBOMERE3_MECE1)
        & (somas["hires_id_agglo"].fillna(0).astype(np.int64) != 0)
    ].copy()
    counts = cut["hires_id_agglo"].astype(np.int64).value_counts()
    unique_ids = set(counts[counts == 1].index.astype(np.int64))
    cut = cut[cut["hires_id_agglo"].astype(np.int64).isin(unique_ids)]
    cut = cut.drop_duplicates("hires_id_agglo")

    ids = np.array(sorted(cut["hires_id_agglo"].astype(np.int64).unique()))
    index = {int(i): n for n, i in enumerate(ids)}
    lore_of = dict(zip(cut["hires_id_agglo"].astype(np.int64), cut["lores_id"].astype(np.int64)))

    clem = pd.read_csv(args.clem)
    clem_of = dict(zip(clem["lore_id"].astype(np.int64), clem["clem_label"].astype(str)))
    hmi = _hmi_labels(Path(args.hmi) if args.hmi else None)

    ei_frames = [pd.read_parquet(f) for f in sorted(Path(args.ei).glob("part-*.parquet"))]
    ei = pd.concat(ei_frames, ignore_index=True) if ei_frames else pd.DataFrame(columns=["neuron_id", "ei_idx"])
    ei_of = dict(zip(ei["neuron_id"].astype(np.int64), ei["ei_idx"].astype(float)))

    weight = {}
    type_votes = {int(i): [0, 0] for i in ids}  # [inh, exc]
    kept_syn = 0
    for shard in sorted(Path(args.synapses).glob("part-*.parquet")):
        df = pd.read_parquet(
            shard,
            columns=[
                "pre_neuron_id",
                "post_neuron_id",
                "type",
                "confidence",
                "bbox_size_x",
                "bbox_size_y",
                "bbox_size_z",
            ],
        )
        pre = df["pre_neuron_id"].astype(np.int64)
        post = df["post_neuron_id"].astype(np.int64)
        mask = pre.isin(index) & post.isin(index) & (pre != post) & (df["confidence"] >= MIN_CONFIDENCE)
        df = df.loc[mask]
        kept_syn += int(len(df))
        vol = (
            df["bbox_size_x"].astype(float)
            * df["bbox_size_y"].astype(float)
            * df["bbox_size_z"].astype(float)
        )
        w = df["confidence"].astype(float).to_numpy() * np.log1p(vol.to_numpy())
        for a, b, ww, typ in zip(
            df["pre_neuron_id"].astype(np.int64),
            df["post_neuron_id"].astype(np.int64),
            w,
            df["type"].astype(int),
        ):
            key = (int(b), int(a))
            weight[key] = weight.get(key, 0.0) + float(ww)
            if typ == 1:
                type_votes[int(a)][0] += 1
            elif typ == 2:
                type_votes[int(a)][1] += 1

    sign = np.ones(len(ids), dtype=np.int8)
    layer = np.array(["L2/3"] * len(ids), dtype="<U4")
    cell_type = np.array(["unk"] * len(ids), dtype="<U16")
    n_hmi = 0
    for i, agglo in enumerate(ids):
        lore = int(lore_of[int(agglo)])
        label = "unk"
        signed = None
        h = hmi.get(lore)
        if h:
            n_hmi += 1
            nt = h["nt"].strip().lower()
            if nt in {"vglut2", "vglut", "glut"}:
                signed = 1
                label = "hmi_exc"
            elif nt in {"gad1b", "gad", "gaba"}:
                signed = -1
                label = "hmi_inh"
            levels = " ".join(h["levels"])
            if "input_one" in levels or "seed" in levels:
                layer[i] = "L4"
            elif "output" in levels or "spn" in h["classifier"].lower():
                layer[i] = "L5"
        if signed is None:
            c = clem_of.get(lore, "")
            if c == "exc":
                signed = 1
                label = "clem_exc"
            elif c == "inh":
                signed = -1
                label = "clem_inh"
        if signed is None and int(agglo) in ei_of:
            idx = float(ei_of[int(agglo)])
            if idx > 1.0 / 3.0:
                signed = 1
                label = "ei_exc"
            elif idx < -1.0 / 3.0:
                signed = -1
                label = "ei_inh"
        if signed is None:
            inh_n, exc_n = type_votes[int(agglo)]
            if exc_n > inh_n and exc_n + inh_n >= 4:
                signed = 1
                label = "syn_exc"
            elif inh_n > exc_n and exc_n + inh_n >= 4:
                signed = -1
                label = "syn_inh"
        if signed is None:
            signed = 1
            label = "unsigned"
        sign[i] = signed
        cell_type[i] = label[:16]
        if layer[i] == "L2/3":
            if signed == 1 and label in {"clem_exc", "hmi_exc", "ei_exc"}:
                layer[i] = "L4"
            elif signed == -1 and label in {"clem_inh", "hmi_inh", "ei_inh"}:
                layer[i] = "L5"

    rows, cols, data = [], [], []
    for (post, pre), ww in weight.items():
        rows.append(index[post])
        cols.append(index[pre])
        data.append(ww * float(sign[index[pre]]))
    W = sp.coo_matrix((data, (rows, cols)), shape=(len(ids), len(ids))).tocsr()
    W.sum_duplicates()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        W_data=W.data.astype(np.float64),
        W_indices=W.indices.astype(np.int32),
        W_indptr=W.indptr.astype(np.int32),
        W_shape=np.array(W.shape, dtype=np.int64),
        root_id=ids,
        sign=sign,
        layer=layer,
        cell_type=cell_type,
    )
    info = {
        "source": "Fish1 frozen agg241003 public tables + CLEM labels + HMI spreadsheet",
        "biology": "Larval zebrafish rhombomere 3, the anterior hindbrain motion-integrator territory",
        "N": int(W.shape[0]),
        "nnz": int(W.nnz),
        "synapses_kept": kept_syn,
        "n_L4": int((layer == "L4").sum()),
        "n_L5": int((layer == "L5").sum()),
        "n_L23": int((layer == "L2/3").sum()),
        "E": int((sign == 1).sum()),
        "I": int((sign == -1).sum()),
        "hmi_overlap": n_hmi,
        "labels": {k: int((cell_type == k).sum()) for k in sorted(set(cell_type.tolist()))},
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info)


if __name__ == "__main__":
    main()
