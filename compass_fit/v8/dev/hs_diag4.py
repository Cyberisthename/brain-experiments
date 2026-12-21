import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v8"); sys.path.insert(0, "/workspace/flybrain/compass_fit/v8/dev")
import chemfly_model as C
from hs_diag2 import gain, calib
def peninfo(m, k, w):
    T = int(15 / 0.0916)
    X, st = m.simulate(np.full(T, w), 0.0916, [k], [1], [1.0], return_state=True)
    return st["DA"]
for cap in (2.0, 1e9):
    C.PEN_CAP = cap
    m = C.Model("CHEMFLY"); k = calib(m)
    print("cap", cap, "k", round(k, 3), [(w, gain(m, k, w)) for w in (0.5, 2, 3, 4)], flush=True)
