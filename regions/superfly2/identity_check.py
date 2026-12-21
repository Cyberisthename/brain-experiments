"""Short-budget identity check: SF2 wrapper with every ingredient OFF must equal v2b exactly."""
import sys, json
sys.path.insert(0, "/workspace/flybrain/regions/superfly2")
import superfly2 as S
S.E.NTRAIN, S.E.NEVAL = 15, 6
a = S.job(("EMPN+SCNC+MGM+TR", 3, {}))
b = S.job(("SUPERFLY2", 3, dict(r_cx=0.5, dmax=1, k_cx=0)))
keys = ["success", "train_food_rate", "wq_final", "steps_to_food"]
print({k: (a[k], b[k]) for k in keys})
same = all((a[k] == b[k]) or (a[k] != a[k] and b[k] != b[k]) for k in keys)
c = S.job(("SUPERFLY2", 3, dict(r_cx=0.7, dmax=3, k_cx=32)))
d = S.job(("SUPERFLY2_RANDWIRE", 3, dict(r_cx=0.7, dmax=3, k_cx=32)))
print("SF2 on:", {k: c[k] for k in keys}, round(c["sec"], 1), "s")
print("RANDWIRE:", {k: d[k] for k in keys}, round(d["sec"], 1), "s")
print("base sec", round(a["sec"], 1), "IDENTICAL" if same else "MISMATCH")
json.dump(dict(identical=bool(same), base=a, off=b), open("out/identity_check.json", "w"), default=str)
