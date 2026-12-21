"""Compass v5 model: 4-population ring (EPG, PEN_L, PEN_R, Delta7) with
target-specific Delta7 chemistry. Rotation is NOT imposed; it comes from
velocity-biased PEN shifted projections. Vectorized over a batch of
parameter sets. Exponential-Euler substeps h <= tau/4."""
from __future__ import annotations
import math
import numpy as np

N = 16
PHI = 2.0 * math.pi * np.arange(N) / N
D = PHI[:, None] - PHI[None, :]
K_LOC = np.exp((np.cos(D) - 1.0) / 0.5); K_LOC /= K_LOC.sum(1, keepdims=True)
K_ANTI = (1.0 - np.cos(D)) / 2.0; K_ANTI /= K_ANTI.sum(1, keepdims=True)
S_PLUS = np.roll(np.eye(N), 1, axis=0)   # PEN_L at j -> EPG j+1
S_MINUS = np.roll(np.eye(N), -1, axis=0)  # PEN_R at j -> EPG j-1

# Structural constants (fixed before freeze; chosen on synthetic inputs only)
STRUCT = dict(J_EE=0.5, W_PE=1.0, W_EP=1.0, W_ED=2.0, W_D=4.0, C_E=0.0, C_P=0.0, C_D=0.0, W_D_P=0.5)
A0 = 0.8


def f(u):
    return np.maximum(0.0, np.tanh(u))


def fp(u):
    # PEN: threshold-linear, capped at 2 (no tanh plateau, so the velocity bias is not squashed)
    return np.clip(u, 0.0, 2.0)


def d7_sign_mats(s_DE, s_DP):
    """s_DE, s_DP: arrays (B, N) or scalars -> per-presynaptic-D7 sign vectors."""
    return np.asarray(s_DE, float), np.asarray(s_DP, float)


def simulate_batch(omega, dt, tau, k, pol, sDE, sDP, theta0=0.0, noise_sigma=0.0, rng=None,
                   struct=STRUCT, return_all=False):
    """omega: (T,) rad/s. tau,k,pol: (B,). sDE,sDP: (B,N) sign*magnitude per D7 unit.
    Returns EPG rate array (T,B,N)."""
    s = struct
    om = np.nan_to_num(np.asarray(omega, float), nan=0.0)
    T = len(om)
    tau = np.asarray(tau, float); k = np.asarray(k, float); pol = np.asarray(pol, float)
    B = tau.shape[0]
    sDE = np.broadcast_to(np.asarray(sDE, float), (B, N)); sDP = np.broadcast_to(np.asarray(sDP, float), (B, N))
    nsub = max(1, int(math.ceil(dt / (tau.min() / 4.0))))
    h = dt / nsub
    a = (1.0 - np.exp(-h / tau))[:, None]
    init = A0 * np.maximum(0.0, np.cos(PHI - theta0))
    E = np.tile(init, (B, 1)); PL = 0.5 * E.copy(); PR = 0.5 * E.copy(); Dd = np.zeros((B, N))
    out = np.empty((T, B, N))
    for t in range(T):
        v = (k * pol * om[t])[:, None]
        for _ in range(nsub):
            dE = Dd * sDE  # D7 presynaptic signed output
            dP = Dd * sDP
            uE = (s["J_EE"] * E @ K_LOC.T + s["W_PE"] * (PL @ S_PLUS.T + PR @ S_MINUS.T)
                  + s["W_D"] * dE @ K_ANTI.T + s["C_E"])
            uL = s["W_EP"] * E * np.maximum(0.0, 1.0 + v) + s["W_D_P"] * dP @ K_ANTI.T + s["C_P"]
            uR = s["W_EP"] * E * np.maximum(0.0, 1.0 - v) + s["W_D_P"] * dP @ K_ANTI.T + s["C_P"]
            uD = s["W_ED"] * E @ K_LOC.T + s["C_D"]
            E = E + a * (f(uE) - E)
            PL = PL + a * (fp(uL) - PL)
            PR = PR + a * (fp(uR) - PR)
            Dd = Dd + a * (f(uD) - Dd)
        if noise_sigma and rng is not None:
            E = E + noise_sigma * rng.normal(size=E.shape)
        out[t] = E
    return out


def pva(X):
    a = np.maximum(X, 0.0)
    z = (a * np.exp(1j * PHI)).sum(-1)
    return np.angle(z), np.abs(z) / (a.sum(-1) + 1e-12)
