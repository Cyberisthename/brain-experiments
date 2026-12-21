
import sys, json, numpy as np; sys.path.insert(0,"/workspace/qk_cancer/code")
from sklearn.metrics import roc_auc_score
CLASSICAL=["LR","SVM_RBF","SVM_LAP","RF","GBM"]; Q="Q_IDEAL"; NB=1000; rng=np.random.default_rng(424242)
def ba(y,pred):
    return 0.5*((pred[y==1]==1).mean()+(pred[y==0]==0).mean())
def metr(y,S,idx):   # mean over repeats of metric on resample idx
    yy=y[idx]; a=np.mean([roc_auc_score(yy,S[r][idx]) for r in range(S.shape[0])]); b=np.mean([ba(yy,(S[r][idx]>0).astype(int)) for r in range(S.shape[0])]); return a,b
def boot_idx(y):
    i0=np.where(y==0)[0]; i1=np.where(y==1)[0]; return np.concatenate([rng.choice(i0,len(i0)),rng.choice(i1,len(i1))])
def run(tag):
    d=np.load(f"/workspace/qk_cancer/results/oof_{tag}.npz"); y=d["y"]; names=[k for k in d.files if k!="y"]; allidx=np.arange(len(y))
    pt={n:metr(y,d[n],allidx) for n in names}
    best=max(CLASSICAL,key=lambda n:pt[n][1])   # best classical by mean BA (selected on same data: favours classical)
    use=[Q,best,"SVM_RBF","LR","Q_SEP_ABL","Q_RANDCIRC_CTRL","RFF_CTRL"]; use=list(dict.fromkeys(use))
    B=[boot_idx(y) for _ in range(NB)]
    bm={n:np.array([metr(y,d[n],ix) for ix in B]) for n in use}
    out={"tag":tag,"n":int(len(y)),"n_pos":int(y.sum()),"best_classical":best,"models":{}}
    for n in names:
        o={"auc":pt[n][0],"ba":pt[n][1]}
        if n in bm:
            o["auc_ci"]=np.percentile(bm[n][:,0],[2.5,97.5]).tolist(); o["ba_ci"]=np.percentile(bm[n][:,1],[2.5,97.5]).tolist()
        out["models"][n]=o
    # paired difference Q - best classical
    for ref in dict.fromkeys([best,"SVM_RBF","LR"]):
        dd=bm[Q]-bm[ref]; pe={"d_auc":pt[Q][0]-pt[ref][0],"d_auc_ci":np.percentile(dd[:,0],[2.5,97.5]).tolist(),"d_ba":pt[Q][1]-pt[ref][1],"d_ba_ci":np.percentile(dd[:,1],[2.5,97.5]).tolist()}
        # sign-flip on per-sample mean correctness difference (balanced by class weights)
        cq=np.mean([((d[Q][r]>0).astype(int)==y) for r in range(d[Q].shape[0])],0); cr=np.mean([((d[ref][r]>0).astype(int)==y) for r in range(d[ref].shape[0])],0)
        w=np.where(y==1,0.5/(y==1).sum(),0.5/(y==0).sum()); di=(cq-cr)*w*len(y)
        obs=di.mean(); flips=rng.choice([-1,1],(20000,len(y))); null=(flips*di[None,:]).mean(1)
        pe["signflip_p_two_sided_ba"]=float((1+np.sum(np.abs(null)>=abs(obs)-1e-15))/(20001)); pe["n_samples_differ"]=int(np.sum(np.abs(cq-cr)>0.5))
        out.setdefault("paired_vs",{})[ref]=pe
    return out
if __name__=="__main__":
    res={t:run(t) for t in sys.argv[1:]}
    json.dump(res,open("/workspace/qk_cancer/results/analysis_A.json","w"),indent=1)
    for t,r in res.items():
        print("==",t,"n",r["n"],"pos",r["n_pos"],"best classical:",r["best_classical"])
        for n,o in r["models"].items():
            ci=lambda k:(" [%.4f,%.4f]"%tuple(o[k])) if k in o else ""
            print(f"  {n:16s} AUC {o['auc']:.4f}{ci('auc_ci')}  BA {o['ba']:.4f}{ci('ba_ci')}")
        for ref,p in r["paired_vs"].items():
            print(f"  Q-{ref}: dAUC {p['d_auc']:+.4f} {np.round(p['d_auc_ci'],4).tolist()} dBA {p['d_ba']:+.4f} {np.round(p['d_ba_ci'],4).tolist()} signflip p={p['signflip_p_two_sided_ba']:.3f} (#samples differing in majority-of-repeats: {p['n_samples_differ']})")
