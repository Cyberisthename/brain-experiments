# LOCKED summary + success criteria evaluation from run/analysis_rows.json
OUT=__import__("os").environ.get("OUT","run")
import json, numpy as np
d = json.load(open(OUT+"/analysis_rows.json")); ref = d["ref"]; rows = d["rows"]; tgt = d["cfg"]["spin_targets"]
def agg(sector, arm, D, spin):
    v = [r for r in rows if r["sector"]==sector and r["arm"]==arm and r["D"]==D and r["spin"]==spin]
    e = np.array([r["err_mHa"] for r in v]); n = len(e)
    se = e.std(ddof=1)/np.sqrt(n) if n > 1 else 0.0
    E = np.mean([r["E"] for r in v])
    return dict(n=n, err=float(e.mean()), se=float(se), E=float(E), S2=float(np.mean([r["S2"] for r in v])), VarS2=float(np.mean([r["VarS2"] for r in v])), dim=float(np.mean([r["dim"] for r in v])))
arms = ["qpu","uniform","noise_standin","noiseless","classical_SCI_topk","oracle_FCI_topk"]
out = {"table": {}, "criteria": {}}
for s in ["Ms0","Ms1"]:
    for D in d["cfg"]["D_list"]:
        for a in arms:
            for spin in [None, tgt[s]]:
                out["table"][f"{s}|D={D}|{a}|spin={spin}"] = agg(s, a, D, spin)
gapFCI = ref["gap_ST_mHa"]
# criterion 1: QPU beats uniform (Ms0, spin target) by > 1.96*sqrt(se1^2+se2^2) at >= 2 of 3 D
c1 = []
for D in d["cfg"]["D_list"]:
    q = out["table"][f"Ms0|D={D}|qpu|spin={tgt['Ms0']}"]; u = out["table"][f"Ms0|D={D}|uniform|spin={tgt['Ms0']}"]
    c1.append(bool(u["err"] - q["err"] > 1.96*np.hypot(q["se"], u["se"])))
out["criteria"]["quantum_signal_vs_uniform"] = dict(per_D=c1, passed=sum(c1) >= 2)
# criterion 2: QPU <= classical SCI top-k + 1.96*se at >= 2 of 3 D (Ms0, spin target)
c2 = []
for D in d["cfg"]["D_list"]:
    q = out["table"][f"Ms0|D={D}|qpu|spin={tgt['Ms0']}"]; c = out["table"][f"Ms0|D={D}|classical_SCI_topk|spin={tgt['Ms0']}"]
    c2.append(bool(q["err"] <= c["err"] + 1.96*q["se"]))
out["criteria"]["usefulness_vs_classical_SCI"] = dict(per_D=c2, passed=sum(c2) >= 2)
# criterion 3: spin purity + S-T gap at largest D (QPU arm, spin targets)
Dm = d["cfg"]["D_list"][-1]
q0 = out["table"][f"Ms0|D={Dm}|qpu|spin={tgt['Ms0']}"]; q1 = out["table"][f"Ms1|D={Dm}|qpu|spin={tgt['Ms1']}"]
gap = 1000*(q1["E"] - q0["E"])
pure = abs(q0["S2"]-tgt["Ms0"]) < 0.01 and q0["VarS2"] < 0.01 and abs(q1["S2"]-tgt["Ms1"]) < 0.01 and q1["VarS2"] < 0.01
out["criteria"]["spin_and_gap"] = dict(S2_Ms0=q0["S2"], Var_Ms0=q0["VarS2"], S2_Ms1=q1["S2"], Var_Ms1=q1["VarS2"], gap_qpu_mHa=gap, gap_FCI_mHa=gapFCI,
                                      gap_ok=abs(gap-gapFCI) < 5.0, spin_pure=bool(pure), passed=bool(pure and abs(gap-gapFCI) < 5.0))
# gaps for every arm at each D (spin targets and no penalty)
out["gaps"] = {}
for D in d["cfg"]["D_list"]:
    for a in arms:
        g_pen = 1000*(out["table"][f"Ms1|D={D}|{a}|spin={tgt['Ms1']}"]["E"] - out["table"][f"Ms0|D={D}|{a}|spin={tgt['Ms0']}"]["E"])
        g_raw = 1000*(out["table"][f"Ms1|D={D}|{a}|spin=None"]["E"] - out["table"][f"Ms0|D={D}|{a}|spin=None"]["E"])
        out["gaps"][f"D={D}|{a}"] = dict(penalty=g_pen, raw=g_raw, FCI=gapFCI)
out["null"] = not out["criteria"]["quantum_signal_vs_uniform"]["passed"]
json.dump(out, open(OUT+"/summary.json","w"), indent=1); print(json.dumps(out["criteria"], indent=1)); print("NULL:", out["null"])
