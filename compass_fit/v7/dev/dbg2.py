import sys; sys.path.insert(0,'.'); import chemfly_model as C, numpy as np
C.BIAS['EPG']=0.2; C.G[('EPG','Delta7')]=8.0
m=C.Model('OLD_LABELS'); W=m.W_fast.toarray(); pen=np.where(m.pen)[0]; ph=m.phi[m.epg_idx]
o=np.argsort(ph); print('EPG phi sorted', np.round(ph[o],2))
N=m.N; R=np.zeros(N); R[m.epg_idx]=0.8*np.maximum(0,np.cos(ph)); h=0.0125; a=1-np.exp(-h/0.05)
v=1.0; L=pen[m.pen_side[pen]>0]; Rr=pen[m.pen_side[pen]<0]; D=np.where(m.fam=='Delta7')[0]
for it in range(1200):
    u=W@R
    u[pen]*=np.maximum(0,1+m.pen_side[pen]*v)
    u+=m.bias
    tgt=np.maximum(0,np.tanh(u)); tgt[pen]=np.clip(u[pen],0,2)
    R+=a*(tgt-R)
    if it%150==0:
        th,_=m.pva(R[m.epg_idx][None]); print(it, round(float(th[0]),2), 'EPG', np.round(R[m.epg_idx][o],2))
        print('   uE parts: PEN', np.round((W[np.ix_(m.epg_idx,pen)]@R[pen])[o],2))
        print('   D7', np.round((W[np.ix_(m.epg_idx,D)]@R[D])[o],2))
