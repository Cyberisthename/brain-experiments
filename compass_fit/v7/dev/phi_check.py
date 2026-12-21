import numpy as np, pandas as pd, pyarrow.feather as pf, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
z = np.load('data/chemfly_net_v783.npz', allow_pickle=True)
ids = z['root_id']; fam = z['fam']; side = z['side']
tab = pf.read_table('/workspace/flybrain/data_sources/flywire_v783/proofread_connections_783.feather',
                    columns=['pre_pt_root_id', 'post_pt_root_id', 'neuropil', 'syn_count'])
pre = tab.column(0).to_numpy(); post = tab.column(1).to_numpy()
m = np.isin(pre, ids) & np.isin(post, ids)
d = pd.DataFrame(dict(pre=pre[m], post=post[m], np_=np.asarray(tab.column(2).to_pylist(), dtype=object)[np.where(m)[0]] if False else tab.column(2).take(np.where(m)[0]).to_pylist(), n=tab.column(3).to_numpy()[m]))
print(d.np_.value_counts().head(10))
idx = {int(r): i for i, r in enumerate(ids)}
d['i'] = d.pre.map(idx); d['j'] = d.post.map(idx)
d.to_parquet('data/chemfly_edges_by_neuropil.parquet')
