import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import eigsh
z = np.load('data/chemfly_net_v783.npz', allow_pickle=True)
fam = z['fam']; side = z['side']; N = len(fam)
d = pd.read_parquet('data/chemfly_edges_by_neuropil.parquet')
def lap_phi(nodes, e):
    loc = {g: k for k, g in enumerate(nodes)}
    e = e[e.i.isin(loc) & e.j.isin(loc)]
    A = sp.coo_matrix((e.n.astype(float), (e.i.map(loc), e.j.map(loc))), shape=(len(nodes),) * 2).tocsr()
    A = A + A.T
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    vals, vecs = np.linalg.eigh(L.toarray())
    return np.arctan2(vecs[:, 2], vecs[:, 1]), vals[:4]
epg = np.where(fam == 'EPG')[0]
eb = d[d.np_ == 'EB']; pb = d[d.np_ == 'PB']
for name, e in [('EB EPG-EPG', eb), ('PB EPG-EPG', pb), ('all EPG-EPG', d)]:
    phi, vals = lap_phi(list(epg), e)
    print(name, np.round(vals, 1))
    P = np.full(N, np.nan); P[epg] = phi
    # PEN shift: input in PB from EPG, output in EB to EPG
    for f in ['PEN_a', 'PEN_b']:
        for s in ['left', 'right']:
            ds = []
            for i in np.where((fam == f) & (side == s))[0]:
                ei = pb[(pb.j == i) & pb.i.isin(epg)]; eo = eb[(eb.i == i) & eb.j.isin(epg)]
                if len(ei) and len(eo):
                    a = np.angle(np.sum(ei.n.values * np.exp(1j * P[ei.i.values])))
                    b = np.angle(np.sum(eo.n.values * np.exp(1j * P[eo.j.values])))
                    ds.append(np.angle(np.exp(1j * (b - a))))
            ds = np.degrees(ds)
            print('  ', f, s, len(ds), round(float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(ds)))))), 1), np.round(ds[:10]))
