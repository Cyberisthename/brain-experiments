"""EXPLORATORY structural inspection of male (MaleCNS v1.0) vs female (FlyWire v783) CX. Not preregistered."""
import os, sys, re, json, numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import pyarrow as pa, pyarrow.feather as pf, pyarrow.compute as pc
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); import flybrain_reservoir as fr
OUT = os.path.join(HERE, "inspect_out"); os.makedirs(OUT, exist_ok=True)
FAM = r'(hDelta|vDelta|Delta7|ExR|EPGt|EPG|PEN|PEG|PFNp|PFNa|PFNm|PFNd|PFNv|PFL|PFR|PFG|FB|FC|FS|FR|ER|LNO|GLNO|LCNO|SAF|SA|SPS-PB|LPsP|IbSpsP|P1-9|P6-8)'
def fam(t):
    if not isinstance(t, str): return "untyped"
    m = re.match(FAM, t); return m.group(1) if m else "other"
INH = {"gaba", "glutamate"}; MOD = {"dopamine", "serotonin", "octopamine"}

def female():
    ann = pd.read_csv(os.path.join(ROOT, "data/ann.tsv"), sep="\t", low_memory=False)
    cx = ann[ann.cell_class == "CX"].drop_duplicates("root_id").set_index("root_id")
    ids = np.array(sorted(cx.index))
    d = pd.read_parquet(os.path.join(ROOT, "data/Drosophila_brain_model/Connectivity_783.parquet"),
                        columns=["Presynaptic_ID", "Postsynaptic_ID", "Excitatory x Connectivity"])
    d = d[d.Presynaptic_ID.isin(ids) & d.Postsynaptic_ID.isin(ids)]
    idx = {r: i for i, r in enumerate(ids)}
    return dict(ids=ids, types=cx.loc[ids, "cell_type"].astype(str).values, nt=cx.loc[ids, "top_nt"].fillna("unknown").values,
                pre=d.Presynaptic_ID.map(idx).values, post=d.Postsynaptic_ID.map(idx).values, w=d["Excitatory x Connectivity"].values.astype(float),
                fru=None)

def male():
    D = os.path.join(HERE, "data")
    ann = pd.read_feather(os.path.join(D, "body-annotations-male-cns-v1.0-minconf-0.5.feather"))
    cx = ann[ann["class"] == "CX"].drop_duplicates("bodyId").set_index("bodyId"); ids = np.array(sorted(cx.index))
    nt = pd.read_feather(os.path.join(D, "body-neurotransmitters-male-cns-v1.0.feather"), columns=["body", "predicted_nt", "consensus_nt"])
    nt = nt[nt.body.isin(ids)].drop_duplicates("body").set_index("body")
    lab = nt.consensus_nt.where(nt.consensus_nt.notna() & (nt.consensus_nt != "unclear"), nt.predicted_nt).reindex(ids).fillna("unknown")
    sign = np.where(lab.isin(INH), -1.0, 1.0)
    t = pf.read_table(os.path.join(D, "connectome-weights-male-cns-v1.0-minconf-0.5.feather"))
    ida = pa.array(ids)
    inp = pc.is_in(t["body_pre"], ida); outp = pc.is_in(t["body_post"], ida)
    touch = t.filter(pc.or_(inp, outp)).to_pandas()
    d = touch[touch.body_pre.isin(ids) & touch.body_post.isin(ids) & (touch.body_pre != touch.body_post)]
    idx = {r: i for i, r in enumerate(ids)}
    pre = d.body_pre.map(idx).values; post = d.body_post.map(idx).values
    return dict(ids=ids, types=cx.loc[ids, "type"].astype(str).values, nt=lab.values, pre=pre, post=post,
                w=d.weight.values.astype(float) * sign[pre], fru=cx.loc[ids, "fruDsx"].fillna("").values,
                instance=cx.loc[ids, "instance"].astype(str).values, side=cx.loc[ids, "somaSide"].astype(str).values,
                status=cx.loc[ids, "statusLabel"].astype(str).values), touch, ann

def stats(G, name):
    N = len(G["ids"]); pre, post, w = G["pre"], G["post"], G["w"]
    A = sp.csr_matrix((np.ones(len(pre)), (pre, post)), shape=(N, N)); A.data[:] = 1
    S = sp.csr_matrix((w, (pre, post)), shape=(N, N))
    fams = np.array([fam(t) for t in G["types"]]); nt = np.asarray(G["nt"])
    r = {"N": int(N), "E": int(A.nnz), "synapses": float(np.abs(w).sum()), "density": A.nnz / (N * (N - 1))}
    r["neurons_by_NT"] = pd.Series(nt).value_counts().to_dict()
    r["neuron_frac_inhib"] = float(np.isin(nt, list(INH)).mean()); r["neuron_frac_mod"] = float(np.isin(nt, list(MOD)).mean())
    syn_by_nt = pd.Series(np.abs(w)).groupby(nt[pre]).sum(); r["synapse_frac_by_NT"] = (syn_by_nt / syn_by_nt.sum()).round(4).to_dict()
    r["edge_frac_inhib"] = float((w < 0).mean()); r["synapse_frac_inhib"] = float(np.abs(w[w < 0]).sum() / np.abs(w).sum())
    r["neurons_by_family"] = pd.Series(fams).value_counts().to_dict()
    ind = np.asarray(A.sum(0)).ravel(); outd = np.asarray(A.sum(1)).ravel()
    for k, x in [("in_degree", ind), ("out_degree", outd)]:
        r[k] = dict(mean=float(x.mean()), median=float(np.median(x)), cv=float(x.std() / x.mean()), max=int(x.max()), p99=float(np.percentile(x, 99)))
    r["corr_in_out_degree"] = float(np.corrcoef(ind, outd)[0, 1])
    Ab = A.astype(bool); recip = Ab.multiply(Ab.T).nnz
    r["reciprocity"] = recip / A.nnz
    # mutual inhibition: reciprocal pairs both inhibitory
    Inh = sp.csr_matrix(((w < 0).astype(float), (pre, post)), shape=(N, N)); Inh.eliminate_zeros()
    r["mutual_inhibition_pairs"] = int(Inh.multiply(Inh.T).nnz // 2)
    r["reciprocal_pairs"] = int(recip // 2)
    U = ((A + A.T) > 0).astype(float); deg = np.asarray(U.sum(1)).ravel()
    tri = np.asarray((U @ U).multiply(U).sum(1)).ravel() / 2
    cc = np.divide(tri, deg * (deg - 1) / 2, out=np.zeros(N), where=deg > 1); r["avg_clustering_undirected"] = float(cc.mean())
    A2 = A @ A
    r["FFL_count"] = float(A2.multiply(A).sum())               # i->j->k and i->k
    r["cycle3_count"] = float(A2.multiply(A.T).sum() / 3)       # i->j->k->i
    # path lengths (hops) from ring/compass input families to steering outputs
    D = shortest_path(A, directed=True, unweighted=True)
    def fset(names): return np.where(np.isin(fams, names))[0]
    paths = {}
    for src in [["ER"], ["EPG"], ["PFN" + x for x in "pamdv"] + ["PFNp", "PFNa", "PFNm", "PFNd", "PFNv"], ["ExR"]]:
        for dst in [["PFL"], ["EPG"]]:
            s_, d_ = fset(src), fset(dst)
            if len(s_) and len(d_):
                M = D[np.ix_(s_, d_)]; f = np.isfinite(M)
                paths[f"{'/'.join(sorted(set(src)))[:12]}->{dst[0]}"] = dict(mean_min_hops=float(np.min(np.where(f, M, np.inf), 1)[np.isfinite(np.min(np.where(f, M, np.inf), 1))].mean()),
                                                                     mean_hops=float(M[f].mean()), frac_reachable=float(f.mean()))
    fin = D[np.isfinite(D) & (D > 0)]; r["mean_shortest_path_all"] = float(fin.mean()); r["frac_pairs_reachable"] = float(np.isfinite(D).mean())
    r["paths"] = paths
    # family-level connectivity matrix (signed synapses)
    fm = pd.DataFrame({"pre": fams[pre], "post": fams[post], "w": w}).groupby(["pre", "post"]).w.agg(["sum", "count"]).reset_index()
    fm.to_csv(os.path.join(OUT, f"{name}_family_matrix.csv"), index=False)
    ring = ["EPG", "PEN", "PEG", "Delta7", "ER", "EPGt", "ExR"]
    rr = fm[fm.pre.isin(ring) & fm.post.isin(ring)].sort_values("sum", key=abs, ascending=False)
    r["ring_family_edges"] = {f"{a}->{b}": dict(signed_syn=float(s), edges=int(c)) for a, b, s, c in rr.values}
    # hubs by type (total synapses in+out per neuron, averaged per type)
    tot = np.asarray(abs(S).sum(0)).ravel() + np.asarray(abs(S).sum(1)).ravel()
    top = np.argsort(-tot)[:50]
    r["top50_hub_types"] = pd.Series(np.asarray(G["types"])[top]).value_counts().head(12).to_dict()
    r["top50_hub_frac_inhib"] = float(np.isin(nt[top], list(INH)).mean())
    hub_deg = ind + outd; t5 = hub_deg >= np.percentile(hub_deg, 95)
    r["top5pct_degree_frac_inhib"] = float(np.isin(nt[t5], list(INH)).mean())
    r["top5pct_degree_types"] = pd.Series(np.asarray(G["types"])[t5]).value_counts().head(10).to_dict()
    # same metrics on a degree-preserving shuffle (one draw) for motif normalization
    g = np.random.default_rng(7); dp, dq, dw, _ = fr.deg(N, pre.copy(), post.copy(), w.copy(), g)
    B = sp.csr_matrix((np.ones(len(dp)), (dp, dq)), shape=(N, N)); B2 = B @ B
    Bi = sp.csr_matrix(((dw < 0).astype(float), (dp, dq)), shape=(N, N)); Bi.eliminate_zeros()
    r["shuffle_ref"] = dict(reciprocity=B.astype(bool).multiply(B.astype(bool).T).nnz / B.nnz, FFL=float(B2.multiply(B).sum()),
                            cycle3=float(B2.multiply(B.T).sum() / 3), mutual_inhibition_pairs=int(Bi.multiply(Bi.T).nnz // 2))
    return r

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    F = female(); M, touch, ann = male()
    np.savez_compressed(os.path.join(HERE, "male_cx_graph.npz"), body_ids=M["ids"], types=M["types"].astype(str), nt=M["nt"].astype(str),
                        sign=np.where(np.isin(M["nt"], list(INH)), -1, 1), pre_idx=M["pre"], post_idx=M["post"], signed_weight=M["w"],
                        instance=M["instance"], soma_side=M["side"], fruDsx=M["fru"].astype(str))
    pd.DataFrame({"pre_bodyId": M["ids"][M["pre"]], "post_bodyId": M["ids"][M["post"]], "signed_weight": M["w"]}).to_parquet(os.path.join(HERE, "male_cx_edges.parquet"))
    pd.DataFrame({"bodyId": M["ids"], "type": M["types"], "family": [fam(t) for t in M["types"]], "nt": M["nt"],
                  "sign": np.where(np.isin(M["nt"], list(INH)), -1, 1), "instance": M["instance"], "somaSide": M["side"], "fruDsx": M["fru"], "status": M["status"]}).to_parquet(os.path.join(HERE, "male_cx_neurons.parquet"))
    res = {"female": stats(F, "female"), "male": stats(M, "male")}
    # male-specific / dimorphic partners of CX
    ids = set(M["ids"]); a = ann.set_index("bodyId")
    inputs = touch[~touch.body_pre.isin(ids) & touch.body_post.isin(ids)]; outputs = touch[touch.body_pre.isin(ids) & ~touch.body_post.isin(ids)]
    def partner(df, col):
        p = df.groupby(col).weight.sum(); info = a.reindex(p.index)
        dm = info.dimorphism.fillna("none")
        out = {"total_syn": int(p.sum()), "syn_by_dimorphism": p.groupby(dm.values).sum().astype(int).to_dict()}
        sel = dm.isin(["male-specific", "sexually dimorphic", "potentially male-specific", "potentially sexually dimorphic"])
        tp = p[sel.values].groupby(info.type[sel.values].fillna("untyped").values).sum().sort_values(ascending=False).head(15)
        out["top_dimorphic_partner_types"] = {k: int(v) for k, v in tp.items()}
        sc = p.groupby(info.superclass.fillna("none").values).sum().sort_values(ascending=False).head(8)
        out["syn_by_superclass"] = {k: int(v) for k, v in sc.items()}
        return out
    res["male_partners"] = {"inputs_to_CX": partner(inputs, "body_pre"), "outputs_from_CX": partner(outputs, "body_post")}
    # CX -> descending neurons (steering)
    dn = outputs.merge(a[["superclass", "type", "dimorphism"]], left_on="body_post", right_index=True)
    dn = dn[dn.superclass == "descending_neuron"]
    res["male_partners"]["CX_to_DN"] = {"syn": int(dn.weight.sum()), "top_DN_types": dn.groupby("type").weight.sum().sort_values(ascending=False).head(10).astype(int).to_dict(),
                                        "dimorphic_DN_syn": int(dn[dn.dimorphism.notna()].weight.sum()),
                                        "dimorphic_DN_types": dn[dn.dimorphism.notna()].groupby("type").weight.sum().sort_values(ascending=False).head(10).astype(int).to_dict()}
    dn_src = dn.merge(pd.DataFrame({"body_pre": M["ids"], "fam": [fam(t) for t in M["types"]]}), on="body_pre")
    res["male_partners"]["CX_to_DN"]["by_CX_family"] = dn_src.groupby("fam").weight.sum().sort_values(ascending=False).head(8).astype(int).to_dict()
    fr_ = pd.Series(M["fru"]); res["male_cx_fru"] = {"counts": fr_[fr_ != ""].value_counts().to_dict(),
        "types_fru": pd.Series(M["types"][fr_.values != ""]).value_counts().head(15).to_dict()}
    res["female_dimorphism_in_CX"] = None
    fa = pd.read_csv(os.path.join(ROOT, "data/ann.tsv"), sep="\t", low_memory=False, usecols=["cell_class", "dimorphism", "fru_dsx"])
    res["female_dimorphism_in_CX"] = {"dimorphism": fa[fa.cell_class == "CX"].dimorphism.value_counts().to_dict(), "fru_dsx": fa[fa.cell_class == "CX"].fru_dsx.value_counts().to_dict()}
    json.dump(res, open(os.path.join(OUT, "inspection.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res, indent=1, default=str))
