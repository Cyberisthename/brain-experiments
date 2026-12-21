import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v8"); sys.path.insert(0, "/workspace/flybrain/compass_fit/v8/dev")
import chemfly_model as C
from hs_diag2 import gain, calib
for gate, cap in [("tanh", 2.0), ("linear", 3.0), ("tanh", 3.0)]:
    C.GATE, C.PEN_CAP = gate, cap
    for arm in ("CHEMFLY", "OLD_LABELS"):
        m = C.Model(arm); k = calib(m)
        print(gate, cap, arm, "k", round(k, 3), [(w, gain(m, k, w)) for w in (0.2, 0.5, 2, 3, 4)], flush=True)
