"""Fit classical correlated generators and learn HW structure."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)


def empirics(X: np.ndarray):
    """1st, 2nd, selected 3rd-order moments. X in {0,1}^{N,n}."""
    N, n = X.shape
    m1 = X.mean(axis=0)
    # centered for correlations
    C = np.cov(X.T)
    # pairwise E[xi xj]
    m2 = (X.T @ X) / N
    # triplets: all i<j<k with |i-j|<=2 or ring neighbors — capped set
    trips = []
    m3 = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if (j - i <= 2 and k - j <= 2) or (i == 0 and k == n - 1):
                    trips.append((i, j, k))
                    m3.append(float(np.mean(X[:, i] * X[:, j] * X[:, k])))
    return {"m1": m1, "m2": m2, "C": C, "trips": trips, "m3": np.array(m3, dtype=np.float64)}


# ---------- pairwise Ising via logistic pseudolikelihood ----------

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_ising_pairwise(X: np.ndarray, l2: float = 1e-2, maxiter: int = 200):
    N, n = X.shape
    # params: h[n], J upper triangle
    nJ = n * (n - 1) // 2
    theta0 = np.zeros(n + nJ)

    def unpack(theta):
        h = theta[:n]
        J = np.zeros((n, n))
        idx = 0
        for i in range(n):
            for j in range(i + 1, n):
                J[i, j] = J[j, i] = theta[n + idx]
                idx += 1
        return h, J

    def nll(theta):
        h, J = unpack(theta)
        loss = 0.0
        for i in range(n):
            field = h[i] + X @ J[i]
            # logistic NLL for x_i
            p = _sigmoid(field)
            xi = X[:, i]
            loss -= np.mean(xi * np.log(p + 1e-12) + (1 - xi) * np.log(1 - p + 1e-12))
        loss += 0.5 * l2 * np.dot(theta, theta)
        return loss

    res = optimize.minimize(nll, theta0, method="L-BFGS-B", options={"maxiter": maxiter})
    h, J = unpack(res.x)
    return {"h": h, "J": J, "nll": float(res.fun), "success": bool(res.success)}


def fit_ising_triplet(X: np.ndarray, trips: list[tuple[int, int, int]], l2: float = 1e-2, maxiter: int = 250):
    N, n = X.shape
    nJ = n * (n - 1) // 2
    nK = len(trips)
    theta0 = np.zeros(n + nJ + nK)

    def unpack(theta):
        h = theta[:n]
        J = np.zeros((n, n))
        idx = 0
        for i in range(n):
            for j in range(i + 1, n):
                J[i, j] = J[j, i] = theta[n + idx]
                idx += 1
        K = theta[n + nJ :]
        return h, J, K

    def local_field(h, J, K, X, i):
        field = h[i] + X @ J[i]
        for t, (a, b, c) in enumerate(trips):
            if i == a:
                field = field + K[t] * X[:, b] * X[:, c]
            elif i == b:
                field = field + K[t] * X[:, a] * X[:, c]
            elif i == c:
                field = field + K[t] * X[:, a] * X[:, b]
        return field

    def nll(theta):
        h, J, K = unpack(theta)
        loss = 0.0
        for i in range(n):
            field = local_field(h, J, K, X, i)
            p = _sigmoid(field)
            xi = X[:, i]
            loss -= np.mean(xi * np.log(p + 1e-12) + (1 - xi) * np.log(1 - p + 1e-12))
        loss += 0.5 * l2 * np.dot(theta, theta)
        return loss

    res = optimize.minimize(nll, theta0, method="L-BFGS-B", options={"maxiter": maxiter})
    h, J, K = unpack(res.x)
    return {"h": h, "J": J, "K": K, "trips": trips, "nll": float(res.fun), "success": bool(res.success)}


def gibbs_sample_ising(h, J, n_samples: int, rng: np.random.Generator, burn: int = 50, thin: int = 2, K=None, trips=None, x0=None):
    n = len(h)
    if x0 is None:
        x = (rng.random(n) < 0.5).astype(np.int8)
    else:
        x = x0.copy()
    out = np.zeros((n_samples, n), dtype=np.int8)
    total = burn + n_samples * thin
    s = 0
    for t in range(total):
        for i in range(n):
            field = h[i] + float(J[i] @ x)
            if K is not None and trips is not None:
                for ti, (a, b, c) in enumerate(trips):
                    if i == a:
                        field += K[ti] * x[b] * x[c]
                    elif i == b:
                        field += K[ti] * x[a] * x[c]
                    elif i == c:
                        field += K[ti] * x[a] * x[b]
            p = _sigmoid(field)
            x[i] = 1 if rng.random() < p else 0
        if t >= burn and (t - burn) % thin == 0:
            out[s] = x
            s += 1
            if s >= n_samples:
                break
    return out


# ---------- order-1 autoregressive (sequential Bernoulli) ----------

def fit_autoregressive(X: np.ndarray, l2: float = 1e-2):
    """P(x_i | x_<i) = sigmoid(a_i + w_i · x_<i)."""
    N, n = X.shape
    params = []
    nll = 0.0
    for i in range(n):
        # features: bias + x_0..x_{i-1}
        if i == 0:
            p = np.clip(X[:, 0].mean(), 1e-4, 1 - 1e-4)
            params.append({"a": float(np.log(p / (1 - p))), "w": np.zeros(0)})
            nll -= np.mean(X[:, 0] * np.log(p) + (1 - X[:, 0]) * np.log(1 - p))
            continue
        F = np.column_stack([np.ones(N), X[:, :i]])
        y = X[:, i]

        def loss(theta):
            z = F @ theta
            p = _sigmoid(z)
            return -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + 0.5 * l2 * np.dot(theta, theta)

        th0 = np.zeros(i + 1)
        res = optimize.minimize(loss, th0, method="L-BFGS-B", options={"maxiter": 100})
        params.append({"a": float(res.x[0]), "w": res.x[1:].astype(np.float64)})
        nll += float(res.fun)
    return {"params": params, "nll": nll, "n": n}


def sample_autoregressive(model, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    n = model["n"]
    X = np.zeros((n_samples, n), dtype=np.int8)
    for i, p in enumerate(model["params"]):
        if i == 0:
            prob = _sigmoid(np.full(n_samples, p["a"]))
        else:
            field = p["a"] + X[:, :i] @ p["w"]
            prob = _sigmoid(field)
        X[:, i] = (rng.random(n_samples) < prob).astype(np.int8)
    return X


def sample_from_counts(counts: dict[str, int], n: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    keys = list(counts.keys())
    w = np.array([counts[k] for k in keys], dtype=np.float64)
    w /= w.sum()
    idx = rng.choice(len(keys), size=n_samples, replace=True, p=w)
    X = np.zeros((n_samples, n), dtype=np.int8)
    for r, i in enumerate(idx):
        for c, ch in enumerate(keys[i]):
            X[r, c] = 1 if ch == "1" else 0
    return X


def fit_all(X: np.ndarray):
    emp = empirics(X)
    print("fitting pairwise Ising...")
    pair = fit_ising_pairwise(X)
    print(f"  pairwise nll={pair['nll']:.4f} success={pair['success']}")
    print("fitting triplet Ising...")
    trip = fit_ising_triplet(X, emp["trips"])
    print(f"  triplet nll={trip['nll']:.4f} success={trip['success']} n_trips={len(emp['trips'])}")
    print("fitting autoregressive...")
    ar = fit_autoregressive(X)
    print(f"  AR nll={ar['nll']:.4f}")

    # serialize
    def ser_ising(d):
        out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items() if k != "trips"}
        if "trips" in d:
            out["trips"] = [list(t) for t in d["trips"]]
        return out

    with open(MODELS / "empirics.json", "w") as f:
        json.dump(
            {
                "m1": emp["m1"].tolist(),
                "m2": emp["m2"].tolist(),
                "trips": emp["trips"],
                "m3": emp["m3"].tolist(),
            },
            f,
        )
    with open(MODELS / "ising_pair.json", "w") as f:
        json.dump(ser_ising(pair), f)
    with open(MODELS / "ising_trip.json", "w") as f:
        json.dump(ser_ising(trip), f)
    # AR
    ar_ser = {"n": ar["n"], "nll": ar["nll"], "params": [{"a": p["a"], "w": p["w"].tolist()} for p in ar["params"]]}
    with open(MODELS / "ar.json", "w") as f:
        json.dump(ar_ser, f)

    np.savez(MODELS / "ising_pair.npz", h=pair["h"], J=pair["J"])
    np.savez(MODELS / "ising_trip.npz", h=trip["h"], J=trip["J"], K=trip["K"], trips=np.array(trip["trips"]))
    return {"emp": emp, "pair": pair, "trip": trip, "ar": ar}


if __name__ == "__main__":
    X = np.load(DATA / "bits_pool_8.npy")
    # subsample for fit speed
    rng = np.random.default_rng(0)
    if len(X) > 8000:
        X = X[rng.choice(len(X), 8000, replace=False)]
    fit_all(X)
