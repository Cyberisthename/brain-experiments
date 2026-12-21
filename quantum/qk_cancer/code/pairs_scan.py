import numpy as np, itertools, json
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
d=np.load('/workspace/qk_cancer/data/tcga_pancan_801.npz'); X,y=d['X'].astype(float),d['y']
# fixed dev/holdout split (seed 20261215), holdout never used in pilot
sss=StratifiedShuffleSplit(1,test_size=0.3,random_state=20261215)
dev,hold=next(sss.split(X,y)); np.save('/workspace/qk_cancer/data/dev_idx.npy',dev); np.save('/workspace/qk_cancer/data/holdout_idx.npy',hold)
Xd,yd=X[dev],y[dev]
print({c:int((yd==c).sum()) for c in np.unique(yd)}, {c:int((y[hold]==c).sum()) for c in np.unique(y)})
res={}
for a,b in itertools.combinations(sorted(set(y)),2):
    m=(yd==a)|(yd==b); Xp,yp=Xd[m],(yd[m]==b).astype(int); accs=[]
    for seed in range(5):
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=seed).split(Xp,yp):
            v=Xp[tr].var(0); top=np.argsort(-v)[:2000]
            F,_=f_classif(Xp[tr][:,top],yp[tr]); F=np.nan_to_num(F); g=top[np.argsort(-F)[:4]]
            sc=StandardScaler().fit(Xp[tr][:,g]); clf=LogisticRegression(C=1.0,max_iter=1000).fit(sc.transform(Xp[tr][:,g]),yp[tr])
            accs.append(balanced_accuracy_score(yp[te],clf.predict(sc.transform(Xp[te][:,g]))))
    res[f"{a}_vs_{b}"]=(float(np.mean(accs)), int(m.sum()))
for k,v in sorted(res.items(), key=lambda kv: kv[1][0]): print(k, v)
