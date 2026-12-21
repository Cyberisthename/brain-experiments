import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v7")
import chemfly_model as C
dt = 0.0916
for arm in ["CHEMFLY", "KO_DA", "KO_mAChRB", "KO_GABAB", "KO_mGluR", "KO_GLIA", "KO_OA"]:
    m = C.Model(arm)
    out = []
    for w in (1.0, 2.0, 4.0):
        T = int(15 / dt)
        X = m.simulate(np.full(T, w), dt, [0.35], [1], [0.5])[:, 0]
        th, R = m.pva(X); burn = int(5 / dt)
        dth = np.angle(np.exp(1j * np.diff(th[burn:])))
        out.append((w, round(float(dth.sum() / (dt * (T - burn - 1)) / w), 2), round(float(R[burn:].mean()), 2)))
    print(arm, out, flush=True)
