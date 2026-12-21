import itertools, numpy as np, model_v5 as m
dt=0.092; T=int(10/dt); burn=int(3/dt)
def vel(s,k,w,tau=0.05,sde=-1.0,sdp=0.75):
    X=m.simulate_batch(np.full(T,w),dt,np.array([tau]),np.array([k]),np.array([1.]),sde,sdp,struct=s)
    th,R=m.pva(X[:,0]); d=np.angle(np.exp(1j*np.diff(th)))/dt
    return float(d[burn:].mean()), float(R[burn:].mean())
res=[]
for JEE,WD,CE,WPE,CP,WEP in itertools.product([0.5,1.0],[2.0,4.0],[-0.5,-0.2,0.0],[1.0,2.0,4.0],[-0.5,-0.2,0.0],[0.5,1.0]):
    s=dict(m.STRUCT, J_EE=JEE, W_D=WD, C_E=CE, W_PE=WPE, C_P=CP, W_EP=WEP)
    v0,R0=vel(s,0.1,0.0)
    if R0<0.3 or abs(v0)>0.05: continue
    lo,hi=0.005,2.0
    for _ in range(12):
        k=(lo*hi)**0.5
        if vel(s,k,1.0)[0]<1.0: lo=k
        else: hi=k
    g=[vel(s,k,w)[0]/w for w in (0.2,0.5,2.0,4.0)]
    Rs=vel(s,k,4.0)[1]
    score=max(abs(np.log(max(x,1e-3))) for x in g)
    res.append((score,(JEE,WD,CE,WPE,CP,WEP),round(k,3),round(R0,2),[round(x,2) for x in g],round(Rs,2)))
res.sort(key=lambda r:r[0])
for r in res[:12]: print(r)
print(len(res))
