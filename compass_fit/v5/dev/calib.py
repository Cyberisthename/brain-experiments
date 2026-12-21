import numpy as np, model_v5 as m, time
dt=0.092; T=int(12/dt); burn=int(3/dt)
oms=[0.0,0.2,0.5,1.0,2.0,4.0]
def curve(tau,k,sde,sdp):
    out=[]
    for w in oms:
        X=m.simulate_batch(np.full(T,w),dt,np.array([tau]),np.array([k]),np.array([1.]),sde,sdp)
        th,R=m.pva(X[:,0]); d=np.angle(np.exp(1j*np.diff(th)))/dt
        out.append((round(float(d[burn:].mean()),2), round(float(R[burn:].mean()),2)))
    return out
t0=time.time()
for tau in [0.02,0.05,0.1,0.15]:
  for k in [0.05,0.1,0.2,0.4]:
    print('chem',tau,k,curve(tau,k,-1.0,0.75),flush=True)
for name,sde,sdp in [('uniform',-0.5,-0.5),('swapped',0.75,-1.0),('dp_unsigned0',-1.0,0.0)]:
    print(name,0.05,0.2,curve(0.05,0.2,sde,sdp))
print(time.time()-t0)
