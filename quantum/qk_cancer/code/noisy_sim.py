
"""Noisy-simulation of the HARDWARE-SIZED kernel run on a FakeFez noise model (snapshot 2025-02-26; NOT current ibm_fez calibration).
Per draw: n_train balanced from DEV, n_test balanced from remaining DEV. Kernel entry = P(0000) of U(x) U(x')^dagger, S shots, via Aer density-matrix + noise model."""
import sys, json, time, itertools, numpy as np; sys.path.insert(0,"/workspace/qk_cancer/code")
from qkc import *
from qkc import _metrics
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeFez
from joblib import Parallel, delayed
NQ=4; NTR=int(sys.argv[1]); NTE=int(sys.argv[2]); S=int(sys.argv[3]); NDRAW=int(sys.argv[4]); TAG=sys.argv[5]
fb=FakeFez(); nm=NoiseModel.from_backend(fb); tgt=fb.target
def best_chain(n=4):
    cm=fb.coupling_map; adj={}
    for a,b in cm.get_edges(): adj.setdefault(a,set()).add(b); adj.setdefault(b,set()).add(a)
    def e2(a,b):
        try: return tgt["cz"][(a,b)].error
        except Exception:
            try: return tgt["cz"][(b,a)].error
            except Exception: return 1.0
    def ro(q): return tgt["measure"][(q,)].error or 0
    best=(9e9,None)
    def dfs(path):
        nonlocal best
        if len(path)==n:
            c=sum(e2(path[i],path[i+1]) for i in range(n-1))+sum(ro(q) for q in path)
            if c<best[0]: best=(c,list(path))
            return
        for nb in adj[path[-1]]:
            if nb not in path: dfs(path+[nb])
    for q in adj: dfs([q])
    return best[1],best[0]
LAYOUT,LCOST=best_chain()
sim=AerSimulator(noise_model=nm,method="density_matrix")
def ucirc(x,g):
    n=len(x); qc=QuantumCircuit(n)
    for i in range(n): qc.ry(g*x[i],i)
    for i in range(n-1): qc.rzz(g*g*x[i]*x[i+1],i,i+1)
    for i in range(n): qc.ry(g*x[i],i)
    return qc
def pair_circ(x,xp,g):
    qc=QuantumCircuit(len(x)); qc.compose(ucirc(x,g),inplace=True); qc.compose(ucirc(xp,g).inverse(),inplace=True); qc.measure_all(); return qc
def run_circs(circs,seed):
    t=transpile(circs,backend=fb,initial_layout=LAYOUT,optimization_level=1,seed_transpiler=seed)
    r=sim.run(t,shots=S,seed_simulator=seed).result(); return [r.get_counts(i) for i in range(len(circs))],t
def probvec(c,n=4):
    v=np.zeros(2**n)
    for k,val in c.items(): v[int(k.replace(" ",""),2)]+=val
    return v/v.sum()
def confusion(cal_counts,n=4):
    # per-qubit confusion from |0000> and |1111> prep (tensored assumption)
    M=[]
    p0=probvec(cal_counts[0]); p1=probvec(cal_counts[1])
    for q in range(n):  # bit q is the q-th from the right in the bitstring
        e0=sum(p0[i] for i in range(2**n) if (i>>q)&1==1); e1=sum(p1[i] for i in range(2**n) if (i>>q)&1==0)
        M.append(np.array([[1-e0,e1],[e0,1-e1]]))
    return M
def mitigate_p0(vec,M,n=4):
    A=np.array([[1.0]])
    for q in reversed(range(n)): A=np.kron(A,M[q])   # qubit n-1 leftmost
    p=np.linalg.solve(A,vec); return float(max(p[0],0))
def svm_pred(Ktr,ytr,Kte,C): return SVC(C=C,kernel="precomputed").fit(Ktr,ytr).decision_function(Kte)
def draw(i):
    r=np.random.default_rng(9000+i); y0=np.where(Y==0)[0]; y1=np.where(Y==1)[0]
    p0=r.permutation(y0); p1=r.permutation(y1)
    tr=np.concatenate([p0[:NTR//2],p1[:NTR//2]]); te=np.concatenate([p0[NTR//2:NTR//2+NTE//2],p1[NTR//2:NTR//2+NTE//2]])
    rest=np.setdiff1d(np.arange(len(Y)),tr)
    R=reduce_fit(XD[tr],Y[tr],NQ,"anova"); Ztr,Zte,Zrest=reduce_apply(R,XD[tr]),reduce_apply(R,XD[te]),reduce_apply(R,XD[rest])
    M=make_models(7000+i); _,pq=tune_fit_predict(M["Q_IDEAL"],Ztr,Y[tr],Zte,7000+i); g,C=pq["g"],pq["C"]
    # ideal kernels
    Kid_tr=qkernel(Ztr,Ztr,g); Kid_te=qkernel(Zte,Ztr,g)
    # hardware-style circuit list
    pairs=[(a,b) for a in range(NTR) for b in range(a+1,NTR)]; tpairs=[(a,b) for a in range(NTE) for b in range(NTR)]
    circs=[pair_circ(Ztr[a],Ztr[b],g) for a,b in pairs]+[pair_circ(Zte[a],Ztr[b],g) for a,b in tpairs]
    cal=[QuantumCircuit(NQ),QuantumCircuit(NQ)]; cal[1].x(range(NQ)); [c.measure_all() for c in cal]
    counts,tc=run_circs(circs+cal,seed=i+1)
    M_=confusion(counts[-2:])
    vecs=[probvec(c) for c in counts[:-2]]
    raw=np.array([v[0] for v in vecs]); mit=np.array([mitigate_p0(v,M_) for v in vecs])
    def build(arr):
        Ktr=np.eye(NTR); 
        for k,(a,b) in enumerate(pairs): Ktr[a,b]=Ktr[b,a]=arr[k]
        Kte=np.zeros((NTE,NTR))
        for k,(a,b) in enumerate(tpairs): Kte[a,b]=arr[len(pairs)+k]
        return Ktr,Kte
    out={"g":g,"C":C,"cz_per_circuit":float(np.mean([t.count_ops().get("cz",0) for t in tc[:len(circs)]])),"depth":float(np.mean([t.depth() for t in tc[:len(circs)]]))}
    yt=Y[te]
    for nm_,(Ktr,Kte) in {"ideal":(Kid_tr,Kid_te),"noisy_raw":build(raw),"noisy_mit":build(mit)}.items():
        s=svm_pred(Ktr,Y[tr],Kte,C); a,b=_metrics(yt,s); out[nm_]={"ba_test":b,"auc_test":a}
        # signed pred agreement with ideal
        out[nm_]["scores"]=s.tolist()
        if nm_!="ideal":
            Kid_all=np.vstack([Kid_te]); out[nm_]["mean_abs_entry_err_te"]=float(np.mean(np.abs(Kte-Kid_te))); out[nm_]["mean_abs_entry_err_tr"]=float(np.mean(np.abs(Ktr-Kid_tr)[np.triu_indices(NTR,1)]))
            # rank/affine: correlation between hw and ideal off-diagonals
            out[nm_]["corr_entries"]=float(np.corrcoef(Kte.ravel(),Kid_te.ravel())[0,1])
        # full-rest test with ideal-only kernel for reference done below
    # classical refs on same 20 train
    sc,_=tune_fit_predict(M["SVM_RBF"],Ztr,Y[tr],Zte,7000+i); out["SVM_RBF"]={"ba_test":_metrics(yt,sc)[1],"auc_test":_metrics(yt,sc)[0]}
    sl,_=tune_fit_predict(M["LR"],Ztr,Y[tr],Zte,7000+i); out["LR"]={"ba_test":_metrics(yt,sl)[1],"auc_test":_metrics(yt,sl)[0]}
    # larger reference test (ideal kernel & classicals) on all remaining dev
    s_q,_=tune_fit_predict(M["Q_IDEAL"],Ztr,Y[tr],Zrest,7000+i); s_c,_=tune_fit_predict(M["SVM_RBF"],Ztr,Y[tr],Zrest,7000+i)
    out["rest_n"]=int(len(rest)); out["rest_Q_ideal_ba"]=_metrics(Y[rest],s_q)[1]; out["rest_SVM_RBF_ba"]=_metrics(Y[rest],s_c)[1]
    return out
XD,Y=load_tcga(("BRCA","LUAD"),"dev")
if __name__=="__main__":
    t0=time.time()
    nj=int(sys.argv[6]) if len(sys.argv)>6 else 4
    res=Parallel(n_jobs=nj)(delayed(draw)(i) for i in range(NDRAW))
    pairs=NTR*(NTR-1)//2+NTE*NTR; circuits=pairs+2; shots=circuits*S
    meta=dict(layout=LAYOUT,layout_cost=LCOST,backend="FakeFez snapshot "+str(fb.properties().last_update_date),NTR=NTR,NTE=NTE,S=S,NDRAW=NDRAW,circuits=circuits,total_shots=shots,est_seconds=2*(-(-circuits//300))+0.00035*shots,seconds_sim=time.time()-t0)
    json.dump({"meta":meta,"draws":res},open(f"/workspace/qk_cancer/results/noisy_{TAG}.json","w"))
    print(json.dumps(meta))
    for k in ["ideal","noisy_raw","noisy_mit","SVM_RBF","LR"]:
        b=np.array([r[k]["ba_test"] for r in res]); print(f"{k:10s} BA(test {NTE}) mean {b.mean():.3f} sd {b.std(ddof=1):.3f}")
    for k in ["noisy_raw","noisy_mit"]:
        print(k,"mean|entry err| te",np.mean([r[k]["mean_abs_entry_err_te"] for r in res]).round(4),"corr",np.mean([r[k]["corr_entries"] for r in res]).round(3))
    print("cz/circ",np.mean([r["cz_per_circuit"] for r in res]),"depth",np.mean([r["depth"] for r in res]))
    print("rest ref BA: Q_ideal",np.mean([r["rest_Q_ideal_ba"] for r in res]).round(4),"SVM_RBF",np.mean([r["rest_SVM_RBF_ba"] for r in res]).round(4))
