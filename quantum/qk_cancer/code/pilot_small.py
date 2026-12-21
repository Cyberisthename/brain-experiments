
"""Regime B: hardware-sized training sets. Balanced n_train=24 (12/12) drawn from DEV, tested on all remaining DEV samples. 40 independent draws."""
import sys, json, time, numpy as np; sys.path.insert(0,"/workspace/qk_cancer/code")
from qkc import *
from qkc import _metrics
from joblib import Parallel, delayed
NQ=int(sys.argv[1]) if len(sys.argv)>1 else 4; NTR=int(sys.argv[2]) if len(sys.argv)>2 else 24; NDRAW=40
X,y=load_tcga(("BRCA","LUAD"),"dev"); names=list(make_models(0).keys())
def draw(i):
    r=np.random.default_rng(5000+i); p0=r.choice(np.where(y==0)[0],NTR//2,replace=False); p1=r.choice(np.where(y==1)[0],NTR//2,replace=False)
    tr=np.concatenate([p0,p1]); te=np.setdiff1d(np.arange(len(y)),tr)
    _,out=outer_fold(X,y,tr,te,NQ,7000+i,names)
    return tr,te,{n:(out[n][0],out[n][1]) for n in names}
t0=time.time(); res=Parallel(n_jobs=8)(delayed(draw)(i) for i in range(NDRAW))
summ={}
for n in names:
    aucs=[];bas=[]
    for tr,te,o in res: a,b=_metrics(y[te],o[n][0]); aucs.append(a); bas.append(b)
    aucs=np.array(aucs);bas=np.array(bas); summ[n]=dict(auc=float(np.nanmean(aucs)),ba=float(bas.mean()),ba_sd=float(bas.std(ddof=1)),ba_per_draw=bas.tolist(),auc_per_draw=aucs.tolist())
json.dump(summ,open(f"/workspace/qk_cancer/results/small_q{NQ}_n{NTR}.json","w"))
print("done",time.time()-t0)
for n in names: print(f"{n:18s} AUC {summ[n]['auc']:.4f} BA {summ[n]['ba']:.4f} sd {summ[n]['ba_sd']:.3f}")
