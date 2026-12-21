
"""Regime A: repeated stratified 5-fold outer CV on DEV set (nested tuning inside). Saves OOF scores per model per repeat."""
import sys, json, time, numpy as np; sys.path.insert(0,"/workspace/qk_cancer/code")
from qkc import *
from joblib import Parallel, delayed
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("--data",default="tcga"); ap.add_argument("--nq",type=int,default=4); ap.add_argument("--reps",type=int,default=10)
ap.add_argument("--red",default="anova"); ap.add_argument("--tag",default="A_tcga_q4"); ap.add_argument("--models",default="ALL"); a=ap.parse_args()
X,y=load_tcga(("BRCA","LUAD"),"dev") if a.data=="tcga" else load_wisconsin()
names=list(make_models(0).keys()) if a.models=="ALL" else a.models.split(",")
jobs=[]
for r in range(a.reps):
    for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=1000+r).split(X,y)):
        jobs.append((r,k,tr,te,1000*r+k))
t0=time.time()
res=Parallel(n_jobs=8,verbose=0)(delayed(outer_fold)(X,y,tr,te,a.nq,seed,names,a.red) for (r,k,tr,te,seed) in jobs)
oof={n:np.full((a.reps,len(y)),np.nan) for n in names}; picks={n:[] for n in names}
for (r,k,tr,te,seed),(te_,out) in zip(jobs,res):
    for n in names: oof[n][r,te]=out[n][0]; picks[n].append(out[n][1])
np.savez(f"/workspace/qk_cancer/results/oof_{a.tag}.npz",y=y,**oof)
json.dump({n:[{kk:(vv if (vv is None or isinstance(vv,str)) else float(vv)) for kk,vv in p.items()} for p in picks[n]] for n in names},open(f"/workspace/qk_cancer/results/picks_{a.tag}.json","w"))
print("done",a.tag,"time",round(time.time()-t0,1),"n",len(y),"pos",int(y.sum()))
for n in names:
    aucs=[roc_auc_score(y,oof[n][r]) for r in range(a.reps)]; bas=[balanced_accuracy_score(y,(oof[n][r]>0).astype(int)) for r in range(a.reps)]
    print(f"{n:18s} AUC {np.mean(aucs):.4f}  BA {np.mean(bas):.4f}")
