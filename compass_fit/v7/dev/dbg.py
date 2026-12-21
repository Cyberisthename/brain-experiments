import sys; sys.path.insert(0,'.')
import numpy as np, chemfly_model as C
m=C.Model('OLD_LABELS')
W=m.W_fast.toarray(); pen=np.where(m.pen)[0]; ph=m.phi[m.epg_idx]
L=pen[m.pen_side[pen]>0]; Rr=pen[m.pen_side[pen]<0]
for S,name in ((L,'L'),(Rr,'R')):
  M=W[np.ix_(m.epg_idx,S)]@W[np.ix_(S,m.epg_idx)]
  z=np.sum(M*np.exp(1j*(ph[:,None]-ph[None,:])))
  print(name, 'two-hop shift deg', round(np.degrees(np.angle(z)),1), 'coherence', round(abs(z)/M.sum(),2), 'mass', round(M.sum(),2))
# Delta7 effective EPG->D7->EPG
D=np.where(m.fam=='Delta7')[0]
M=W[np.ix_(m.epg_idx,D)]@W[np.ix_(D,m.epg_idx)]
z=np.sum(M*np.exp(1j*(ph[:,None]-ph[None,:]))); print('D7 loop', np.degrees(np.angle(z)), abs(z)/np.abs(M).sum())
dt=0.0916; T=int(8/dt)
import types
X=m.simulate(np.full(T,2.0),dt,[0.5],[1],[1.0])
th,R=m.pva(X[:,0]); print(np.round(th[::8],2))
# mini sim
N=m.N; R=np.zeros(N); R[m.epg_idx]=0.8*np.maximum(0,np.cos(ph-0.0)); h=0.0125; a=1-np.exp(-h/0.05)
v=1.0
for it in range(800):
    u=W@R
    u[pen]*=np.maximum(0,1+m.pen_side[pen]*v)
    u+=m.bias
    tgt=np.maximum(0,np.tanh(u)); tgt[pen]=np.clip(u[pen],0,2)
    R+=a*(tgt-R)
    if it%100==0:
        th,_=m.pva(R[m.epg_idx][None]); print(it, round(float(th[0]),2), 'PEN L', round(R[L].sum(),2), 'R', round(R[Rr].sum(),2), 'EPG sum', round(R[m.epg_idx].sum(),2), 'D7', round(R[D].sum(),2), 'ER', round(R[m.er_idx].mean(),2))
