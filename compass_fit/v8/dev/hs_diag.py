import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v8")
import chemfly_model as C
dt = 0.0916
def gain(m, k, w, c=1.0):
    T = int(15 / dt); X = m.simulate(np.full(T, w), dt, [k], [1], [c])[:, 0]
    th, R = m.pva(X); b = int(5 / dt); d = np.angle(np.exp(1j * np.diff(th[b:])))
    return round(float(d.sum() / (dt * (T - b - 1)) / w), 2), round(float(R[b:].mean()), 2)
for arm, k in [("CHEMFLY", 0.394), ("OLD_LABELS", 0.237)]:
    m = C.Model(arm)
    print(arm, [(w,) + gain(m, k, w) for w in (0.5, 1, 2, 3, 4)], flush=True)
