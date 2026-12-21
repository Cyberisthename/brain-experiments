import sys, time, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v7")
import chemfly_model as C
dt = 0.0916
def run(arm, w, k=0.3, pol=1, c=1.0, T_s=10, seed=0):
    m = C.Model(arm, seed)
    T = int(T_s / dt)
    X = m.simulate(np.full(T, w), dt, [k], [pol], [c])[:, 0]
    th, R = m.pva(X)
    burn = int(3 / dt)
    dth = np.angle(np.exp(1j * np.diff(th[burn:])))
    return dth.sum() / (dt * (T - burn - 1)), R[burn:].mean(), X[-1].max()
for arm in sys.argv[1:]:
    t0 = time.time()
    for w in (0.0, 0.5, 1.0, 2.0):
        print(arm, w, [round(x, 3) for x in run(arm, w)], round(time.time() - t0, 1), flush=True)
