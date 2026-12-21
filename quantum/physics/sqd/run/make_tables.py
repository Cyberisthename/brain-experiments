# Formats run_n2/summary.json into markdown tables (presentation only; no new analysis choices).
import json
s = json.load(open("run_n2/summary.json")); T = s["table"]
arms = ["qpu","uniform","noise_standin","noiseless","classical_SCI_topk","oracle_FCI_topk"]
tgt = {"Ms0": 0.0, "Ms1": 2.0}
for sec in ["Ms0","Ms1"]:
    print(f"\n### Sector {sec} — error vs exact (mHa), mean ± 95% CI (1.96·s.e., n seeds); ⟨S²⟩ / Var(S²); mean dim\n")
    print("| D | arm | no penalty | ⟨S²⟩ / Var | spin_sq=%g | ⟨S²⟩ / Var | dim |" % tgt[sec]); print("|---|---|---|---|---|---|---|")
    for D in [2500,10000,40000]:
        for a in arms:
            r0 = T[f"{sec}|D={D}|{a}|spin=None"]; r1 = T[f"{sec}|D={D}|{a}|spin={tgt[sec]}"]
            f = lambda r: f"{r['err']:.2f} ± {1.96*r['se']:.2f} (n={r['n']})" if r['n']>1 else f"{r['err']:.2f} (det.)"
            print(f"| {D} | {a} | {f(r0)} | {r0['S2']:.3f} / {r0['VarS2']:.3f} | {f(r1)} | {r1['S2']:.3f} / {r1['VarS2']:.3f} | {r1['dim']:.0f} |")
print("\n### Singlet–triplet gap (mHa), exact = %.2f\n" % list(s["gaps"].values())[0]["FCI"])
print("| D | arm | gap with spin targets | gap no penalty |"); print("|---|---|---|---|")
for k, g in s["gaps"].items():
    D, a = k.split("|"); print(f"| {D[2:]} | {a} | {g['penalty']:.2f} | {g['raw']:.2f} |")
print("\n### Criteria\n```\n" + json.dumps(s["criteria"], indent=1) + "\n```\nNULL: " + str(s["null"]))
