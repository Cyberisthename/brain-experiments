import sys, json, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v7")
import chemfly_model as C
dt = 0.0916
ov = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
for kk, vv in ov.get("G", {}).items():
    a, b = kk.split("<"); C.G[(a, b)] = vv
for kk, vv in ov.get("BIAS", {}).items(): C.BIAS[kk] = vv
arms = ov.get("arms", ["CHEMFLY", "OLD_LABELS"])
k = ov.get("k", 0.3)
for arm in arms:
    m = C.Model(arm, 0)
    res = []
    for w in (0.0, 1.0, 3.0):
        T = int(12 / dt)
        X = m.simulate(np.full(T, w), dt, [k], [1], [1.0])[:, 0]
        th, R = m.pva(X); burn = int(4 / dt)
        dth = np.angle(np.exp(1j * np.diff(th[burn:])))
        res.append((w, round(dth.sum() / (dt * (T - burn - 1)), 3), round(R[burn:].mean(), 2), round(X[-1].max(), 2), round(X[-1].mean(), 2)))
    print(arm, res, flush=True)
