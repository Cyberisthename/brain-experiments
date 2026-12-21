import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v8"); sys.path.insert(0, "/workspace/flybrain/compass_fit/v8/dev")
import chemfly_model as C
from hs_diag2 import gain, calib
m = C.Model("CHEMFLY")
for f in np.unique(m.fam): print(f, np.round(np.unique(m.da_mask[m.fam == f]), 3))
for nm in ["pen_only"]:
    m = C.Model("CHEMFLY"); m.da_mask[~m.pen] = 0.0
    k = calib(m); print(nm, "k", round(k, 3), [(w, gain(m, k, w)) for w in (0.5, 2, 3, 4)], flush=True)
    m = C.Model("CHEMFLY"); m.da_mask[~m.pen] = 0.0; m.slow_on["mAChRB"] = False
    k = calib(m); print(nm, "+noB k", round(k, 3), [(w, gain(m, k, w)) for w in (0.5, 2, 3, 4)], flush=True)
