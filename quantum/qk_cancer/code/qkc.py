
"""qkc.py - quantum-kernel cancer pilot core (DRAFT pilot; not a frozen official run)."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.metrics.pairwise import laplacian_kernel, rbf_kernel

DATA="/workspace/qk_cancer/data/"
def load_tcga(pair=("BRCA","LUAD"), subset="dev"):
    d=np.load(DATA+"tcga_pancan_801.npz"); X,y=d["X"].astype(np.float64),d["y"]
    idx=np.load(DATA+("dev_idx.npy" if subset=="dev" else "holdout_idx.npy"))
    X,y=X[idx],y[idx]; m=(y==pair[0])|(y==pair[1])
    return X[m],(y[m]==pair[1]).astype(int)
def load_wisconsin():
    from sklearn.datasets import load_breast_cancer
    d=load_breast_cancer(); return d.data.astype(float), d.target.astype(int)

# ---------- train-only reduction ----------
def reduce_fit(Xtr,ytr,nq,mode="anova",rng=None,prefilter=2000):
    top=np.argsort(-Xtr.var(0))[:prefilter]
    if mode=="anova":
        F,_=f_classif(Xtr[:,top],ytr); F=np.nan_to_num(F); g=top[np.argsort(-F)[:nq]]
    elif mode=="random":   # scrambled-gene control: random genes (train-only fit; label-blind)
        g=rng.choice(top,nq,replace=False)
    else: raise ValueError(mode)
    mu=Xtr[:,g].mean(0); sd=Xtr[:,g].std(0)+1e-9
    return dict(g=g,mu=mu,sd=sd)
def reduce_apply(R,X): return np.clip((X[:,R["g"]]-R["mu"])/R["sd"],-3,3)

# ---------- numpy statevector feature maps (qubit 0 = axis 1) ----------
def _apply1(psi,U,q,n):  # psi (N,2,..,2)
    psi=np.moveaxis(np.tensordot(psi,U,axes=([q+1],[1])),-1,q+1); return psi
def _ry(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-s],[s,c]],dtype=complex)
def _rx(t): c,s=np.cos(t/2),np.sin(t/2); return np.array([[c,-1j*s],[-1j*s,c]],dtype=complex)
def _batch1(psi,mats,q):  # per-sample 1q gate: mats (N,2,2)
    psi=np.moveaxis(psi,q+1,-1); out=np.einsum("nab,n...b->n...a",mats,psi); return np.moveaxis(out,-1,q+1)
def _ryb(t): c,s=np.cos(t/2),np.sin(t/2); M=np.zeros((len(t),2,2),complex); M[:,0,0]=c;M[:,0,1]=-s;M[:,1,0]=s;M[:,1,1]=c; return M
def _rxb(t): c,s=np.cos(t/2),np.sin(t/2); M=np.zeros((len(t),2,2),complex); M[:,0,0]=c;M[:,1,1]=c;M[:,0,1]=-1j*s;M[:,1,0]=-1j*s; return M
def feature_states(X,gamma,entangle=True,ctrl=None):
    """Ideal state per row. Primary map: RY(g x_i) on each qubit; RZZ(g^2 x_i x_{i+1}) on an OPEN CHAIN; RY(g x_i).
    ctrl=dict(axis,w,v,perm) gives a random-parameter control circuit of identical depth."""
    N,n=X.shape; X=np.asarray(X,float)
    if ctrl is not None: X=X[:,ctrl["perm"]]*ctrl["w"][None,:]
    psi=np.zeros((N,)+(2,)*n,complex); psi[(slice(None),)+(0,)*n]=1
    axes=ctrl["axis"] if ctrl is not None else ["y"]*n
    bat=lambda ax,t:(_ryb(t) if ax=="y" else _rxb(t))
    for q in range(n): psi=_batch1(psi,bat(axes[q],gamma*X[:,q]),q)
    if entangle:
        idx=np.indices((2,)*n).reshape(n,-1); z=1-2*idx
        phase=np.zeros((N,2**n))
        for q in range(n-1):
            v=ctrl["v"][q] if ctrl is not None else 1.0
            phase+= (gamma**2*v*X[:,q]*X[:,q+1])[:,None]*(z[q]*z[q+1])[None,:]
        psi=psi*np.exp(-0.5j*phase).reshape((N,)+(2,)*n)
    for q in range(n): psi=_batch1(psi,bat(axes[q],gamma*X[:,q]),q)
    return psi.reshape(N,-1)
def qkernel(A,B,gamma,**kw):
    SA=feature_states(A,gamma,**kw); SB=SA if B is A else feature_states(B,gamma,**kw)
    return np.abs(SA.conj()@SB.T)**2

# ---------- models: grid (12 configs each), fit -> decision score ----------
def _score_from_model(clf,Xte):
    if hasattr(clf,"decision_function"): return clf.decision_function(Xte)
    return clf.predict_proba(Xte)[:,1]-0.5
Cs4=[0.1,1,10,100]
def _kern_models():
    return dict()
class Model:
    def __init__(s,name,grid,kind,fn): s.name,s.grid,s.kind,s.fn=name,grid,kind,fn
def make_models(ctrl_seed):
    rng=np.random.default_rng(ctrl_seed)
    def ctrl_for(n): return dict(axis=list(rng.choice(["x","y"],n)),w=rng.uniform(0.5,1.5,n),v=rng.uniform(0.5,1.5,n),perm=rng.permutation(n))
    M={}
    M["LR"]=Model("LR",[dict(C=c) for c in np.logspace(-2,3,12)],"x",lambda p,Xtr,ytr,Xte,rs:_score_from_model(LogisticRegression(C=p["C"],max_iter=2000).fit(Xtr,ytr),Xte))
    M["SVM_RBF"]=Model("SVM_RBF",[dict(C=c,g=g) for c in Cs4 for g in (0.03,0.1,0.3)],"x",lambda p,Xtr,ytr,Xte,rs:_score_from_model(SVC(C=p["C"],gamma=p["g"]).fit(Xtr,ytr),Xte))
    M["SVM_LAP"]=Model("SVM_LAP",[dict(C=c,g=g) for c in Cs4 for g in (0.03,0.1,0.3)],"x",lambda p,Xtr,ytr,Xte,rs:_score_from_model(SVC(C=p["C"],kernel="precomputed").fit(laplacian_kernel(Xtr,Xtr,gamma=p["g"]),ytr),laplacian_kernel(Xte,Xtr,gamma=p["g"])))
    M["RF"]=Model("RF",[dict(d=d,l=l,mf=mf) for d in (2,4,None) for l in (1,3) for mf in ("sqrt",None)],"x",lambda p,Xtr,ytr,Xte,rs:_score_from_model(RandomForestClassifier(200,max_depth=p["d"],min_samples_leaf=p["l"],max_features=p["mf"],random_state=rs,n_jobs=1).fit(Xtr,ytr),Xte))
    M["GBM"]=Model("GBM",[dict(lr=lr,d=d,n=n) for lr in (0.05,0.2) for d in (1,2,3) for n in (50,150)],"x",lambda p,Xtr,ytr,Xte,rs:_score_from_model(GradientBoostingClassifier(learning_rate=p["lr"],max_depth=p["d"],n_estimators=p["n"],random_state=rs).fit(Xtr,ytr),Xte))
    def rff(p,Xtr,ytr,Xte,rs):
        r=np.random.default_rng(rs); W=r.normal(0,np.sqrt(2*p["g"]),(Xtr.shape[1],200)); b=r.uniform(0,2*np.pi,200)
        f=lambda X:np.sqrt(2/200)*np.cos(X@W+b); return _score_from_model(SVC(C=p["C"],kernel="linear").fit(f(Xtr),ytr),f(Xte))
    M["RFF_CTRL"]=Model("RFF_CTRL",[dict(C=c,g=g) for c in Cs4 for g in (0.03,0.1,0.3)],"x",rff)
    qg=(0.15,0.3,0.6)
    def qk(entangle,ctrl=None):
        def f(p,Xtr,ytr,Xte,rs):
            S=feature_states(np.vstack([Xtr,Xte]),p["g"],entangle=entangle,ctrl=ctrl); A,B=S[:len(Xtr)],S[len(Xtr):]
            return _score_from_model(SVC(C=p["C"],kernel="precomputed").fit(np.abs(A.conj()@A.T)**2,ytr),np.abs(B.conj()@A.T)**2)
        return f
    grid=[dict(C=c,g=g) for c in Cs4 for g in qg]
    M["Q_IDEAL"]=Model("Q_IDEAL",grid,"q",qk(True))
    M["Q_SEP_ABL"]=Model("Q_SEP_ABL",grid,"q",qk(False))   # no ZZ entangler: classically trivial product-state kernel
    M["Q_RANDCIRC_CTRL"]=Model("Q_RANDCIRC_CTRL",grid,"q",lambda p,Xtr,ytr,Xte,rs,_c={}:qk(True,_c.setdefault(Xtr.shape[1],ctrl_for(Xtr.shape[1])))(p,Xtr,ytr,Xte,rs))
    return M

def _metrics(y,s):
    try: auc=roc_auc_score(y,s)
    except Exception: auc=np.nan
    return auc, balanced_accuracy_score(y,(s>0).astype(int))
def tune_fit_predict(model,Xtr,ytr,Xte,seed,inner=3):
    skf=StratifiedKFold(inner,shuffle=True,random_state=seed); folds=list(skf.split(Xtr,ytr)); best=(-9,0)
    for gi,p in enumerate(model.grid):
        sc=[]
        for a,b in folds:
            s=model.fn(p,Xtr[a],ytr[a],Xtr[b],seed); auc,ba=_metrics(ytr[b],s); sc.append(np.nan_to_num(auc)+ba)
        m=np.mean(sc)
        if m>best[0]+1e-12: best=(m,gi)
    p=model.grid[best[1]]; return model.fn(p,Xtr,ytr,Xte,seed), p

def outer_fold(X,y,tr,te,nq,seed,names,red_mode="anova"):
    rng=np.random.default_rng(seed+991)
    R=reduce_fit(X[tr],y[tr],nq,red_mode,rng); Xtr,Xte=reduce_apply(R,X[tr]),reduce_apply(R,X[te])
    M=make_models(seed); out={}
    for nm in names:
        s,p=tune_fit_predict(M[nm],Xtr,y[tr],Xte,seed); out[nm]=(s,p)
    return te,out
