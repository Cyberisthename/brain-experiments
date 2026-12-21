import sys, itertools, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v7")
import chemfly_model as C
dt = 0.0916
arm = sys.argv[1]
def test(m, k):
    out = []
    for w in (0.0, 0.5, 1.0, 2.0):
        T = int(12 / dt)
        X = m.simulate(np.full(T, w), dt, [k], [1], [1.0])[:, 0]
        th, R = m.pva(X); burn = int(4 / dt)
        dth = np.angle(np.exp(1j * np.diff(th[burn:])))
        out.append((round(dth.sum() / (dt * (T - burn - 1)), 2), round(R[burn:].mean(), 2)))
    return out
for ge, gp, gd, ger, gpe in itertools.product((0.0, 0.3), (1.0, 2.0), (1.0, 2.0, 4.0), (0.0, 0.5), (1.0, 2.0)):
    C.G[("EPG", "EPG")] = ge
    for p in ("PEN_a", "PEN_b"):
        C.G[("EPG", p)] = gp; C.G[(p, "EPG")] = gpe
    C.G[("EPG", "Delta7")] = gd; C.G[("EPG", "ER")] = ger
    m = C.Model(arm)
    print(ge, gp, gd, ger, gpe, test(m, 0.5), flush=True)
