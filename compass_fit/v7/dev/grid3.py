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
        out.append((round(float(dth.sum() / (dt * (T - burn - 1))), 2), round(float(R[burn:].mean()), 2)))
    return out
for be, gep, gd, ger, gee in itertools.product((0.2, 0.5, 1.0), (1.0, 2.0, 4.0), (2.0, 4.0, 8.0), (0.0, 0.5), (0.0, 0.5)):
    C.BIAS["EPG"] = be
    for p in ("PEN_a", "PEN_b"):
        C.G[("EPG", p)] = gep; C.G[(p, "EPG")] = 1.0
    C.G[("EPG", "Delta7")] = gd; C.G[("EPG", "ER")] = ger; C.G[("EPG", "EPG")] = gee
    m = C.Model(arm)
    r = test(m, 0.5)
    good = all(x[1] > 0.3 for x in r) and abs(r[0][0]) < 0.05 and abs(r[2][0]) > 0.1 and abs(r[3][0]) > abs(r[2][0]) > abs(r[1][0])
    print(be, gep, gd, ger, gee, r, "***" if good else "", flush=True)
