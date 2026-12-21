import sys, numpy as np
sys.path.insert(0, "/workspace/flybrain/compass_fit/v8")
import chemfly_model as C
dt = 0.0916
def gain(m, k, w, c=1.0):
    T = int(15 / dt); X = m.simulate(np.full(T, w), dt, [k], [1], [c])[:, 0]
    th, R = m.pva(X); b = int(5 / dt); d = np.angle(np.exp(1j * np.diff(th[b:])))
    return round(float(d.sum() / (dt * (T - b - 1)) / w), 2)
def calib(m, c=1.0):
    lo, hi = 0.01, 4.0
    for _ in range(18):
        k = (lo*hi)**.5
        g = gain(m, k, 1.0, c)
        lo, hi = (k, hi) if g < 1 else (lo, k)
    return k
if __name__ == "__main__":
    variants = {
     "base": {}, "slow_off": dict(slow=False), "da_off+slow_off": dict(slow=False, da=False),
     "all_off(chem labels)": dict(slow=False, da=False, oa=False, glia=False, plastic=False),
     "labels_old_only": dict(labels="old"),
    }
    for nm, up in variants.items():
        s = C.arm_spec("CHEMFLY"); s.update(up)
        m = C.Model(s)
        k = calib(m)
        print(nm, "k", round(k, 3), [(w, gain(m, k, w)) for w in (0.5, 2, 3, 4)], flush=True)
