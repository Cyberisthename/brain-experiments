import json,numpy as np,sys
from scipy.optimize import least_squares
sys.path.insert(0,'.')
from load_data import n0_n
old=json.load(open('/workspace/ibmq/qdr/data/counts_A_ramsey.json'))
new=json.load(open('data/counts_eureka_qpu_val.json'))
def ser(c,kind,tag=None):
    d={}
    for k,v in c.items():
        p=k.split('_')
        if p[0]!=kind: continue
        t=float(p[2][1:]); n0,n=n0_n(v); d.setdefault(t,{})[p[1]]=(n0,n)
    ts=sorted(t for t in d if 'Y' in d[t])
    return np.array(ts),np.array([d[t]['X'] for t in ts]),np.array([d[t]['Y'] for t in ts])
def model(p,t):
    V,T2,w,phi=p; e=V*np.exp(-t/T2)
    return 0.5*(1+e*np.cos(w*t+phi)),0.5*(1+e*np.sin(w*t+phi))
def fit(t,X,Y):
    px=X[:,0]/X[:,1]; py=Y[:,0]/Y[:,1]
    best=None
    for w0 in np.linspace(-0.03,0.03,13):
        r=least_squares(lambda p:np.r_[model(p,t)[0]-px,model(p,t)[1]-py],[0.95,80,w0,0],bounds=([0,1,-0.2,-np.pi],[1.2,1e4,0.2,np.pi]))
        if best is None or r.cost<best.cost: best=r
    J=best.jac; cov=np.linalg.pinv(J.T@J)*2*best.cost/max(1,len(t)*2-4)
    return best.x,np.sqrt(np.diag(cov)),px,py
out={}
to,Xo,Yo=ser(old,'ramsey'); tn,Xn,Yn=ser(new,'ramsey')
for name,(t,X,Y) in {'QDR_old':(to,Xo,Yo),'QPUVAL_new':(tn,Xn,Yn)}.items():
    p,se,px,py=fit(t,X,Y)
    out[name]={'delays':t.tolist(),'p0x':px.round(3).tolist(),'p0y':py.round(3).tolist(),
      'V0':p[0],'T2_us':p[1],'omega_rad_us':p[2],'freq_kHz':p[2]/2/np.pi*1e3,'phi':p[3],'se':se.tolist()}
# anchors
for t in (0.0,40.0):
    i=list(to).index(t) if t in to else None; j=list(tn).index(t)
    out[f'anchor_{t:g}']={'old':None if i is None else [Xo[i,0]/Xo[i,1],Yo[i,0]/Yo[i,1]],'new':[Xn[j,0]/Xn[j,1],Yn[j,0]/Yn[j,1]]}
# anchor-only refit: keep old V0,T2; fit omega,phi on anchors 0,40 only; score on 6 new delays
po=out['QDR_old']; m=np.isin(tn,[0,40]); nd=~m
pxn=Xn[:,0]/Xn[:,1]; pyn=Yn[:,0]/Yn[:,1]
r=least_squares(lambda q:np.r_[model([po['V0'],po['T2_us'],q[0],q[1]],tn[m])[0]-pxn[m],model([po['V0'],po['T2_us'],q[0],q[1]],tn[m])[1]-pyn[m]],[0.005,0],bounds=([-0.2,-np.pi],[0.2,np.pi]))
def tvd(p):
    a,b=model(p,tn[nd]); return float(0.5*(np.mean(abs(a-pxn[nd]))+np.mean(abs(b-pyn[nd]))))
out['tvd_new_delays']={'old_params_frozen':tvd([po['V0'],po['T2_us'],po['omega_rad_us'],po['phi']]),
 'anchor_refit_omega_phi':tvd([po['V0'],po['T2_us'],*r.x]),'anchor_refit_params':r.x.tolist(),
 'full_refit_ceiling':tvd(list(out['QPUVAL_new'].values())[3:7] if False else [out['QPUVAL_new'][k] for k in ('V0','T2_us','omega_rad_us','phi')])}
print(json.dumps(out,indent=1,default=float)); json.dump(out,open('audit/drift_investigation.json','w'),indent=1,default=float)
