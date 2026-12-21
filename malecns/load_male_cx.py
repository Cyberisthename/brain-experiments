"""Male CX loader (MaleCNS v1.0). Mirrors flybrain_reservoir.load_cx() for FlyWire:
neurons = all bodies with annotation class == "CX"; induced subgraph; weight = synapse count
(minconf 0.5 table, no threshold, as female uses Shiu's 'Excitatory x Connectivity' unthresholded);
sign = Shiu et al. 2024 rule per presynaptic neuron (Dale): gaba or glutamate -> -1, all others -> +1.
NT label = consensus_nt (fallback predicted_nt if consensus missing/unclear)."""
import os, numpy as np, pandas as pd, pyarrow.feather as pf, pyarrow.compute as pc
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INHIB = {"gaba", "glutamate"}

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "male_cx_graph.npz")

def load_male_cx(return_meta=False):
    # memory-light path: the extracted graph saved by inspect_cx.py (same row-order-preserving filter of the same table)
    if not return_meta and os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=False)
        return len(z["body_ids"]), z["pre_idx"], z["post_idx"], z["signed_weight"]
    ann = pd.read_feather(os.path.join(D, "body-annotations-male-cns-v1.0-minconf-0.5.feather"),
                          columns=["bodyId", "class", "type", "statusLabel", "somaSide"])
    ids = np.array(sorted(set(ann.bodyId[ann["class"] == "CX"])))
    nt = pd.read_feather(os.path.join(D, "body-neurotransmitters-male-cns-v1.0.feather"),
                         columns=["body", "predicted_nt", "consensus_nt"])
    nt = nt[nt.body.isin(ids)].drop_duplicates("body").set_index("body")
    lab = nt.consensus_nt.where(nt.consensus_nt.notna() & (nt.consensus_nt != "unclear"), nt.predicted_nt)
    lab = lab.reindex(ids)
    sign = np.where(lab.isin(INHIB), -1.0, 1.0)
    t = pf.read_table(os.path.join(D, "connectome-weights-male-cns-v1.0-minconf-0.5.feather"))
    s = pa_ids = None
    import pyarrow as pa
    pa_ids = pa.array(ids)
    t = t.filter(pc.and_(pc.is_in(t["body_pre"], pa_ids), pc.is_in(t["body_post"], pa_ids)))
    d = t.to_pandas(); d = d[d.body_pre != d.body_post]
    idx = {r: i for i, r in enumerate(ids)}
    pre = d.body_pre.map(idx).values; post = d.body_post.map(idx).values
    w = d.weight.values.astype(float) * sign[pre]
    if return_meta:
        return len(ids), pre, post, w, dict(nt_labels=lab.fillna("missing").value_counts().to_dict(),
            ann=ann[ann["class"] == "CX"], self_loops_dropped=int((t.to_pandas().body_pre == t.to_pandas().body_post).sum()))
    return len(ids), pre, post, w
