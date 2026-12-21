import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v8"); sys.path.insert(0, "/workspace/flybrain/compass_fit/v8/dev")
import chemfly_model as C
from hs_diag2 import gain, calib
for g in ("linear", "tanh"):
    C.GATE = g
    for arm in ("CHEMFLY", "EM_LABELS"):
        m = C.Model(arm)
        for c in (0.5, 0.25):
            k = calib(m, c); print(g, arm, c, "k", round(k, 3), [(w, gain(m, k, w, c)) for w in (0.2, 0.5, 2, 3, 4)], flush=True)
