import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v8"); sys.path.insert(0, "/workspace/flybrain/compass_fit/v8/dev")
import chemfly_model as C
from hs_diag2 import gain, calib
def run(nm, mk, gate):
    C.GATE = gate; m = mk(); k = calib(m)
    print(gate, nm, "k", round(k, 3), [(w, gain(m, k, w)) for w in (0.2, 0.5, 2, 3, 4)], flush=True)
def pen_only():
    m = C.Model("CHEMFLY"); m.da_mask[~m.pen] = 0.0; return m
def no_da():
    return C.Model("KO_DA")
def no_slowB():
    return C.Model("KO_mAChRB")
for g in ("linear", "tanh"):
    run("KO_DA", no_da, g); run("KO_mAChRB", no_slowB, g)
run("DA_pen_only", pen_only, "tanh")
