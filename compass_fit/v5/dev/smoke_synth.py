import sys,time,numpy as np
sys.argv=['x']; sys.path.insert(0,'.')
import run_experiment_v5 as R
t0=time.time()
for arm in R.ARMS:
    for sdp,seed in R.arm_configs(arm)[:2]:
        sDE,sDP=R.signs_for(arm, sdp or 0.0, seed)
        for tau in R.TAU_GRID:
            cal=R.calibrate_k(tau,sDE,sDP)
            syn,ok=R.synthetic_check(tau,cal['k'],1,sDE,sDP)
            print(arm,sdp,seed,tau,{k:round(v,3) if isinstance(v,float) else v for k,v in cal.items()},ok,[round(r['gain_slope'],2) for r in syn],[round(r['R_mean'],2) for r in syn],flush=True)
print('t',time.time()-t0)
# timing: fake omega 47k frames, batch of 16 at tau 0.02
om=np.random.default_rng(0).normal(0,1.5,5000)
t1=time.time()
R.M.simulate_batch(om,0.092,np.full(16,0.02),np.full(16,0.3),np.ones(16),np.full((16,16),-1.),np.full((16,16),.5))
print('5000 frames tau0.02 x16:',time.time()-t1)
