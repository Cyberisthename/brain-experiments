
"""Label-permutation null (1000 perms) for full pipeline (train-only selection + nested tuning), single 5-fold outer split (random_state=1000)."""
import sys, json, time, numpy as np; sys.path.insert(0,"/workspace/qk_cancer/code")
from qkc import *
from qkc import _metrics
from joblib import Parallel, delayed
NQ=4; NPERM=int(sys.argv[1]) if len(sys.argv)>1 else 1000; names=["Q_IDEAL","SVM_RBF"]
X,y=load_tcga(("BRCA","LUAD"),"dev")
def stat(yy,pseed):
    ba={n:[] for n in names}; au={n:[] for n in names}
    for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=1000).split(X,yy)):
        _,out=outer_fold(X,yy,tr,te,NQ,pseed*10+k,names)
        for n in names:
            s=out[n][0]; a,b=_metrics(yy[te],s); ba[n].append(b); au[n].append(a)
    return {n:(float(np.mean(ba[n])),float(np.nanmean(au[n]))) for n in names}
obs=stat(y,0); print("obs",obs,flush=True)
rng=np.random.default_rng(20261216); perms=[rng.permutation(y) for _ in range(NPERM)]
t0=time.time()
null=Parallel(n_jobs=8)(delayed(stat)(p,i+1) for i,p in enumerate(perms))
res={"obs":obs,"null":null,"nperm":NPERM,"seconds":time.time()-t0}
for n in names:
    nb=np.array([q[n][0] for q in null]); na=np.array([q[n][1] for q in null])
    res[n]={"p_ba":float((1+np.sum(nb>=obs[n][0]))/(1+NPERM)),"p_auc":float((1+np.sum(na>=obs[n][1]))/(1+NPERM)),"null_ba_mean":float(nb.mean()),"null_ba_max":float(nb.max()),"null_auc_mean":float(na.mean()),"null_auc_max":float(na.max())}
json.dump(res,open("/workspace/qk_cancer/results/perm_null.json","w"))
print(json.dumps({k:v for k,v in res.items() if k not in("null",)},indent=1))
