import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v7")
import chemfly_model as C
dt = 0.0916
for arm in sys.argv[1:]:
    for seed in ([0, 1] if arm in ("SCRAMBLED_RECEPTORS", "RANDOM_WIRING", "PARAM_NUISANCE") else [0]):
        m = C.Model(arm, seed)
        out = []
        for w in (0.0, 0.5, 1.0, 2.0, 4.0):
            T = int(15 / dt)
            X = m.simulate(np.full(T, w), dt, [0.5, 0.5, 0.5], [1, 1, 1], [0.5, 1.0, 2.0])
            r = []
            for b in range(3):
                th, R = m.pva(X[:, b]); burn = int(5 / dt)
                dth = np.angle(np.exp(1j * np.diff(th[burn:])))
                r.append((round(float(dth.sum() / (dt * (T - burn - 1))), 2), round(float(np.nanmean(R[burn:])), 2)))
            out.append(r)
        print(arm, seed, out, flush=True)
