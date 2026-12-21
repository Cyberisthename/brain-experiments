import sys, time, numpy as np, model_v5 as m
dt=0.092; T=int(20/dt); burn=int(3/dt)
def run(tau,k,sde=-1.0,sdp=0.75,struct=None):
    oms=[0.0,0.2,0.5,1.0,2.0,4.0]; res=[]
    for w in oms:
        X=m.simulate_batch(np.full(T,w),dt,np.array([tau]),np.array([k]),np.array([1.]),sde,sdp,struct=struct or m.STRUCT)
        th,R=m.pva(X[:,0]); d=np.angle(np.exp(1j*np.diff(th)))/dt
        res.append((w, round(float(d[burn:].mean()),3), round(float(R[burn:].mean()),3), round(float(X[burn:,0].max()),2)))
    return res
if __name__=='__main__':
    t0=time.time()
    for tau in [0.02,0.05,0.1,0.15]:
        for k in [float(x) for x in sys.argv[1:]] or [0.5]:
            print(tau,k,run(tau,k))
    print('s',time.time()-t0)
