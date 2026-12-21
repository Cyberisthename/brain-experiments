#!/usr/bin/env python3
"""Frozen analysis for AUTOCARTOGRAPHY — synthetic recovery + null gate.

No QPU. Causal Memory Tensor with exponential memory kernel for K;
pair interaction L fit on train pair timings; H3 holds out other timings
on the same pairs (pair-specific L cannot transfer to never-seen pairs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
ET = ZoneInfo("America/New_York")

SOURCES = [25, 37, 44, 46, 47, 48, 57]
NEIGH = {37, 44, 46}
# A1: fit K on {2,48}; hold {8,20} (+ validation {5,12,32})
TAU_SCREEN = np.array([2.0, 8.0, 20.0, 48.0])
TAU_FIT = np.array([2.0, 48.0])
TAU_TRAIN = TAU_FIT  # alias: train/fit singles for K
TAU_HELD = np.array([5.0, 8.0, 12.0, 20.0, 32.0])
L_PAIRS = [(37, 44), (44, 46), (37, 46), (25, 48)]
L_TAU_TRAIN = [2.0, 48.0]  # A1
L_TAU_HELD = [8.0, 20.0]  # A1
HELD_PAIRS_EXPLORATORY = [(37, 46), (25, 48)]
N_BOOT = 2000
N_PERM = 2000
SEED = 20261103
AMENDMENT = "A1"


@dataclass
class Setting:
    kind: str
    tau: float
    sources: tuple[int, ...]
    phi: float
    split: str
    z: complex
    n_shots: int = 512


def subtract_baseline(settings: list[Setting]) -> list[Setting]:
    ids = [s for s in settings if s.kind == "identity"]
    z0 = np.mean([s.z for s in ids]) if ids else 0j
    return [Setting(s.kind, s.tau, s.sources, s.phi, s.split, s.z - z0, s.n_shots) for s in settings]


def holm_bonferroni(pvals: list[float], alpha=0.05) -> list[bool]:
    m = len(pvals)
    order = np.argsort(pvals)
    out = [False] * m
    for rank, idx in enumerate(order):
        thresh = alpha / (m - rank)
        if pvals[idx] <= thresh:
            out[idx] = True
        else:
            break
    return out


def interpolate_K(K_star, j, tau):
    ts = sorted({t for (jj, t) in K_star if jj == j})
    if not ts:
        return 0j
    if tau <= ts[0]:
        return K_star.get((j, ts[0]), 0j)
    if tau >= ts[-1]:
        return K_star.get((j, ts[-1]), 0j)
    for a, b in zip(ts[:-1], ts[1:]):
        if a <= tau <= b:
            w = (tau - a) / (b - a)
            return (1 - w) * K_star[(j, a)] + w * K_star[(j, b)]
    return 0j


def simulate_world(K_star: dict, L_star: dict, sigma=0.03, seed=SEED) -> list[Setting]:
    rng = np.random.default_rng(seed)
    settings: list[Setting] = []

    def add(kind, tau, sources, phi, split, true_z):
        noise = complex(rng.normal(0, sigma), rng.normal(0, sigma))
        settings.append(Setting(kind, float(tau), tuple(sources), float(phi), split, true_z + noise, 512))

    for split, n_id in (("train", 12), ("held", 4)):
        for _ in range(n_id):
            add("identity", 56.0, (), 0.0, split, 0j)

    phases = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
    for tau in TAU_TRAIN:
        for j in SOURCES:
            for phi in phases:
                K = K_star.get((j, float(tau)), 0j)
                u = complex(math.cos(phi), math.sin(phi))
                add("single", tau, (j,), phi, "train", K * u)

    for tau in TAU_HELD:
        for j in SOURCES:
            for phi in phases:
                K = interpolate_K(K_star, j, float(tau))
                u = complex(math.cos(phi), math.sin(phi))
                add("single", tau, (j,), phi, "held", K * u)

    for a, b in L_PAIRS:
        for tau in L_TAU_TRAIN + L_TAU_HELD:
            split = "train" if tau in L_TAU_TRAIN else "held"
            for phi in phases:
                Ka = K_star.get((a, float(tau)), interpolate_K(K_star, a, float(tau)))
                Kb = K_star.get((b, float(tau)), interpolate_K(K_star, b, float(tau)))
                L = L_star.get((tuple(sorted((a, b))), float(tau)), 0j)
                # If L only defined on train taus, interpolate/carry for held tau truth
                if L == 0j and L_star:
                    # carry nearest train L amplitude with decay
                    Lt = L_star.get((tuple(sorted((a, b))), 2.0), 0j)
                    L = Lt * math.exp(-(float(tau) - 2.0) / 20.0)
                u = complex(math.cos(phi), math.sin(phi))
                add("pair", tau, (a, b), phi, split, Ka * u + Kb * u + L * (u * u))
    return settings


def make_K_star():
    """Tau-dependent K identifiable with A1 fit on {2,48}: keep SNR at 48µs (mem~28)."""
    K = {}
    for j, amp0 in [(37, 0.32), (44, 0.28), (46, 0.30), (25, 0.08), (47, 0.06), (48, 0.05), (57, 0.09)]:
        for tau in set(list(TAU_SCREEN) + list(TAU_HELD) + list(L_TAU_HELD) + list(L_TAU_TRAIN)):
            decay = math.exp(-float(tau) / 28.0)
            phase = 0.45 if j in NEIGH else -0.25
            K[(j, float(tau))] = amp0 * decay * complex(math.cos(phase), math.sin(phase))
    return K


def make_L_star():
    L = {}
    for pair, amp in [((37, 44), 0.28), ((44, 46), 0.26), ((37, 46), 0.30), ((25, 48), 0.22)]:
        for tau in L_TAU_TRAIN + L_TAU_HELD:
            L[(tuple(sorted(pair)), float(tau))] = amp * math.exp(-float(tau) / 28.0) * complex(0.7, 0.3)
    return L


# ----- models -----
def gather_singles(settings, split=None):
    out = []
    for s in settings:
        if s.kind != "single":
            continue
        if split and s.split != split:
            continue
        out.append(s)
    return out


def demod_K_grid(singles):
    """Empirical K[(j,tau)] via demodulation."""
    buckets = {}
    for s in singles:
        key = (s.sources[0], float(s.tau))
        buckets.setdefault(key, []).append(s.z * complex(math.cos(s.phi), -math.sin(s.phi)))
    return {k: complex(np.mean(v)) for k, v in buckets.items()}


def fit_exp_kernel(singles_train):
    """K_j(t)=(a_j+ib_j) exp(-t/tau_j). Params: 3 per source."""
    # Organize observations demodulated
    obs = []  # (j_idx, t, re, im)
    j_index = {j: i for i, j in enumerate(SOURCES)}
    for s in singles_train:
        u = complex(math.cos(s.phi), math.sin(s.phi))
        dem = s.z * complex(u.real, -u.imag)
        obs.append((j_index[s.sources[0]], s.tau, dem.real, dem.imag))
    if not obs:
        return None

    def unpack(theta):
        # theta: for each j: a, b, log_tau
        P = {}
        for i, j in enumerate(SOURCES):
            a, b, log_tau = theta[3 * i : 3 * i + 3]
            P[j] = (a, b, math.exp(log_tau))
        return P

    def resid(theta):
        P = unpack(theta)
        r = []
        for ji, t, re, im in obs:
            j = SOURCES[ji]
            a, b, tau = P[j]
            dec = math.exp(-t / max(tau, 1e-3))
            r.append(a * dec - re)
            r.append(b * dec - im)
        return np.asarray(r)

    theta0 = []
    for j in SOURCES:
        theta0.extend([0.05, 0.0, math.log(25.0)])
    theta0 = np.asarray(theta0)
    res = least_squares(resid, theta0, max_nfev=2000)
    P = unpack(res.x)
    return {"params": P, "cost": float(res.cost), "k": 3 * len(SOURCES), "theta": res.x.tolist()}


def predict_exp(P, j, t):
    a, b, tau = P[j]
    dec = math.exp(-t / max(tau, 1e-3))
    return complex(a, b) * dec


def fit_static(singles_train):
    """Per-source complex mean (no tau)."""
    buckets = {j: [] for j in SOURCES}
    for s in singles_train:
        u = complex(math.cos(s.phi), math.sin(s.phi))
        dem = s.z * complex(u.real, -u.imag)
        buckets[s.sources[0]].append(dem)
    P = {j: (complex(np.mean(v)) if v else 0j) for j, v in buckets.items()}
    return {"params": P, "k": 2 * len(SOURCES)}


def predict_static(P, j, t):
    return P[j]


def mse_singles(singles, predict_fn):
    if not singles:
        return 0.0, 0.0
    err = []
    for s in singles:
        u = complex(math.cos(s.phi), math.sin(s.phi))
        y = s.z
        yhat = predict_fn(s.sources[0], s.tau) * u
        err.append(abs(y - yhat) ** 2)
    mse = float(np.mean(err))
    # bits NLL gaussian 2D with var=mse/2 per real dim ≈ mse total for complex
    sigma2 = max(mse / 2.0, 1e-12)
    nll = float(np.mean([abs(singles[i].z - predict_fn(singles[i].sources[0], singles[i].tau) * complex(math.cos(singles[i].phi), math.sin(singles[i].phi))) ** 2 / (2 * sigma2) + math.log(2 * math.pi * sigma2) for i in range(len(singles))]) / math.log(2))
    return mse, nll


def bic(n, mse, k):
    mse = max(mse, 1e-12)
    return float(n * math.log(mse) + k * math.log(max(n, 2)))


def fit_L(pair_settings, K_predict):
    """L_jk(t)=(c_re+i c_im)*exp(-t/tau_L) with shared tau_L; 2 params/pair + 1."""
    # Collect demodulated residual vs t for each pair
    by = {tuple(sorted(p)): [] for p in L_PAIRS}
    for s in pair_settings:
        key = tuple(sorted(s.sources))
        if key not in by:
            continue
        u = complex(math.cos(s.phi), math.sin(s.phi))
        a, b = s.sources
        resid = s.z - (K_predict(a, s.tau) + K_predict(b, s.tau)) * u
        dem = resid / (u * u)
        by[key].append((s.tau, dem))

    def pack(theta):
        tau_L = math.exp(theta[0])
        amps = {}
        for i, p in enumerate(L_PAIRS):
            amps[tuple(sorted(p))] = complex(theta[1 + 2 * i], theta[2 + 2 * i])
        return tau_L, amps

    def resid(theta):
        tau_L, amps = pack(theta)
        r = []
        for p, rows in by.items():
            if not rows:
                continue
            c = amps[p]
            for t, dem in rows:
                pred = c * math.exp(-t / max(tau_L, 1e-3))
                r.append(pred.real - dem.real)
                r.append(pred.imag - dem.imag)
        return np.asarray(r) if r else np.zeros(1)

    if not any(by.values()):
        return {"tau_L": 20.0, "amps": {}, "k": 0}

    theta0 = [math.log(20.0)]
    for _ in L_PAIRS:
        theta0.extend([0.05, 0.02])
    theta0 = np.asarray(theta0, dtype=float)
    res = least_squares(resid, theta0, max_nfev=3000)
    tau_L, amps = pack(res.x)
    return {"tau_L": tau_L, "amps": amps, "k": 1 + 2 * len(L_PAIRS), "theta": res.x.tolist()}


def predict_pair(K_predict, Lmodel, s, use_L=True):
    u = complex(math.cos(s.phi), math.sin(s.phi))
    a, b = s.sources
    y = (K_predict(a, s.tau) + K_predict(b, s.tau)) * u
    if use_L and Lmodel and Lmodel.get("amps"):
        key = tuple(sorted((a, b)))
        c = Lmodel["amps"].get(key, 0j)
        tau_L = max(float(Lmodel.get("tau_L", 20.0)), 1e-3)
        y = y + c * math.exp(-s.tau / tau_L) * (u * u)
    return y


def evaluate(settings: list[Setting], label: str) -> dict:
    settings = subtract_baseline(settings)
    train_s = gather_singles(settings, "train")
    held_s = gather_singles(settings, "held")
    pairs_all = [s for s in settings if s.kind == "pair"]
    pairs_train = [s for s in pairs_all if s.split == "train"]
    pairs_held = [s for s in pairs_all if s.split == "held"]

    static = fit_static(train_s)
    kern = fit_exp_kernel(train_s)
    assert kern is not None

    def pred_k(j, t):
        return predict_exp(kern["params"], j, t)

    def pred_st(j, t):
        return predict_static(static["params"], j, t)

    mse_st_tr, nll_st_tr = mse_singles(train_s, pred_st)
    mse_k_tr, nll_k_tr = mse_singles(train_s, pred_k)
    mse_st_h, nll_st_h = mse_singles(held_s, pred_st)
    mse_k_h, nll_k_h = mse_singles(held_s, pred_k)
    mse_0_h = float(np.mean([abs(s.z) ** 2 for s in held_s])) if held_s else 0.0

    # H1: demodulated |K|; sigma from identity controls; Rayleigh p on |mean|
    # (sign-flip perm has p-floor ~0.125 with n_phi=4 and cannot pass Holm)
    ids = [s for s in settings if s.kind == "identity" and s.split == "train"]
    if ids:
        sigma = float(np.sqrt(np.mean([abs(s.z) ** 2 for s in ids]) / 2.0))  # per real/imag
    else:
        sigma = 0.03
    sigma = max(sigma, 1e-6)
    # H1 detection on all screening taus (A1); uses train+held singles (held not for K fit)
    all_singles = gather_singles(settings, None)
    h1 = []
    pvals = []
    rng = np.random.default_rng(SEED)
    for j in SOURCES:
        for tau in TAU_SCREEN:
            rows = [s for s in all_singles if s.sources == (j,) and abs(s.tau - tau) < 1e-9]
            if len(rows) < 2:
                continue
            dem = np.array([s.z * complex(math.cos(s.phi), -math.sin(s.phi)) for s in rows], dtype=complex)
            Khat = np.mean(dem)
            n = len(dem)
            se = sigma / math.sqrt(n)  # SE per real/imag of mean
            # Under null, Re/Im ~ N(0,se^2) => |K|/se ~ Rayleigh(1) ; P(|K|>r)=exp(-r^2/(2 se^2))
            r = abs(Khat)
            p = float(math.exp(- (r ** 2) / (2 * se ** 2)))
            p = min(max(p, 1e-300), 1.0)
            boots = []
            noise = se  # parametric bootstrap
            for _ in range(N_BOOT):
                samp = Khat + complex(rng.normal(0, se), rng.normal(0, se))
                # bias-correct toward sampling distribution of mean under estimated Khat
                boots.append(abs(complex(rng.normal(Khat.real, se), rng.normal(Khat.imag, se))))
            lo, hi = np.quantile(boots, [0.025, 0.975])
            h1.append({
                "j": j,
                "tau": float(tau),
                "abs_K": float(r),
                "se": float(se),
                "ci_abs_K": [float(lo), float(hi)],
                "p": p,
                "sigma_id": sigma,
            })
            pvals.append(p)
    reject = holm_bonferroni(pvals) if pvals else []
    for i, rflag in enumerate(reject):
        h1[i]["holm_reject"] = bool(rflag)
    n_reject = int(sum(1 for x in h1 if x.get("holm_reject")))
    n_neigh = int(sum(1 for x in h1 if x.get("holm_reject") and x["j"] in NEIGH))
    h1_pass = bool(n_neigh >= 2 or n_reject >= 3)

    # H2: bootstrap Δmse static-K on held singles; BIC train prefers kernel
    rng2 = np.random.default_rng(SEED + 1)
    if held_s:
        err_s = np.array([abs(s.z - pred_st(s.sources[0], s.tau) * complex(math.cos(s.phi), math.sin(s.phi))) ** 2 for s in held_s])
        err_k = np.array([abs(s.z - pred_k(s.sources[0], s.tau) * complex(math.cos(s.phi), math.sin(s.phi))) ** 2 for s in held_s])
        deltas = []
        n = len(err_s)
        for _ in range(N_BOOT):
            idx = rng2.integers(0, n, size=n)
            deltas.append(float(np.mean(err_s[idx] - err_k[idx])))
        d_mean = float(np.mean(deltas))
        dlo, dhi = float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))
        bic_st = bic(len(train_s), mse_st_tr, static["k"])
        bic_k = bic(len(train_s), mse_k_tr, kern["k"])
        h2 = {
            "delta_mse_static_minus_K": d_mean,
            "ci": [dlo, dhi],
            "bic_static": bic_st,
            "bic_K": bic_k,
            "bic_prefers_K": bic_k < bic_st,
            "held_mse_static": mse_st_h,
            "held_mse_K": mse_k_h,
            "held_nll_static": nll_st_h,
            "held_nll_K": nll_k_h,
            "pass": bool(dlo > 0 and bic_k < bic_st),
        }
    else:
        h2 = {"pass": False}

    # H3: fit L on train pair taus; score held pair taus
    Lhat = fit_L(pairs_train, pred_k)
    if pairs_held:
        err_add = []
        err_L = []
        for s in pairs_held:
            y_add = predict_pair(pred_k, Lhat, s, use_L=False)
            y_L = predict_pair(pred_k, Lhat, s, use_L=True)
            err_add.append(abs(s.z - y_add) ** 2)
            err_L.append(abs(s.z - y_L) ** 2)
        err_add = np.asarray(err_add)
        err_L = np.asarray(err_L)
        rng3 = np.random.default_rng(SEED + 2)
        deltas = []
        n = len(err_add)
        for _ in range(N_BOOT):
            idx = rng3.integers(0, n, size=n)
            deltas.append(float(np.mean(err_add[idx] - err_L[idx])))
        d_mean = float(np.mean(deltas))
        dlo, dhi = float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))
        # BIC: additive vs +L (4 pairs * 2 real * n_train_tau)
        mse_add_tr = float(np.mean([abs(s.z - predict_pair(pred_k, Lhat, s, False)) ** 2 for s in pairs_train])) if pairs_train else 1.0
        mse_L_tr = float(np.mean([abs(s.z - predict_pair(pred_k, Lhat, s, True)) ** 2 for s in pairs_train])) if pairs_train else 1.0
        k_add = kern["k"]
        k_L = kern["k"] + int(Lhat.get("k", 0))
        bic_add = bic(max(len(pairs_train), 2), mse_add_tr, k_add)
        bic_L = bic(max(len(pairs_train), 2), mse_L_tr, k_L)
        base_delta = float(np.mean(err_add - err_L))
        # Permutation: refit L after sign-flipping train pair residuals (destroys interaction), score held
        ge = 0
        # Precompute train design leftovers
        train_recs = []
        for s in pairs_train:
            u = complex(math.cos(s.phi), math.sin(s.phi))
            a, b = s.sources
            resid = s.z - (pred_k(a, s.tau) + pred_k(b, s.tau)) * u
            dem = resid / (u * u)
            train_recs.append((s, dem))
        for _ in range(N_PERM):
            # signed null world
            signed = []
            for s, dem in train_recs:
                sg = rng3.choice([-1.0, 1.0])
                # rebuild z with flipped interaction residual only
                u = complex(math.cos(s.phi), math.sin(s.phi))
                a, b = s.sources
                z_null = (pred_k(a, s.tau) + pred_k(b, s.tau)) * u + (dem * sg) * (u * u)
                signed.append(Setting(s.kind, s.tau, s.sources, s.phi, s.split, z_null, s.n_shots))
            L_null = fit_L(signed, pred_k)
            err_Ln = np.asarray([abs(s.z - predict_pair(pred_k, L_null, s, True)) ** 2 for s in pairs_held])
            err_an = np.asarray([abs(s.z - predict_pair(pred_k, L_null, s, False)) ** 2 for s in pairs_held])
            # under null, L should not improve; compare improvement
            if float(np.mean(err_an - err_Ln)) >= base_delta:
                ge += 1
        p_perm = (ge + 1) / (N_PERM + 1)
        h3 = {
            "delta_mse_additive_minus_L": d_mean,
            "ci": [dlo, dhi],
            "bic_additive": bic_add,
            "bic_L": bic_L,
            "bic_prefers_L": bic_L < bic_add,
            "perm_p": p_perm,
            "held_mse_additive": float(np.mean(err_add)),
            "held_mse_L": float(np.mean(err_L)),
            "n_L_params": int(Lhat.get("k", 0)),
            "L_tau": float(Lhat.get("tau_L", 0.0)),
            "pass": bool(dlo > 0 and bic_L < bic_add and p_perm < 0.05),
        }
    else:
        h3 = {"pass": False, "reason": "no held pairs"}

    return {
        "label": label,
        "n_train_singles": len(train_s),
        "n_held_singles": len(held_s),
        "n_train_pairs": len(pairs_train),
        "n_held_pairs": len(pairs_held),
        "models": {
            "independent_held_mse": mse_0_h,
            "static_train_mse": mse_st_tr,
            "Kexp_train_mse": mse_k_tr,
            "static_held_mse": mse_st_h,
            "Kexp_held_mse": mse_k_h,
            "static_held_nll_bits": nll_st_h,
            "Kexp_held_nll_bits": nll_k_h,
            "k_static": static["k"],
            "k_Kexp": kern["k"],
        },
        "kernel_params": {str(j): {"a": v[0], "b": v[1], "tau": v[2]} for j, v in kern["params"].items()},
        "H1": {"tests": h1, "pass": h1_pass, "n_reject": n_reject, "n_neigh_reject": n_neigh},
        "H2": h2,
        "H3": h3,
        "n_boot": N_BOOT,
        "n_perm": N_PERM,
        "_pred_k": pred_k,
        "_kern": kern,
        "_Lhat": Lhat if pairs_train else {},
    }


def recovery_error(pred_k, K_star):
    nums = dens = 0.0
    for (j, t), v in K_star.items():
        if t not in set(float(x) for x in TAU_TRAIN):
            continue
        nums += abs(pred_k(j, t) - v) ** 2
        dens += abs(v) ** 2
    return float(math.sqrt(nums / max(dens, 1e-12)))



def z_from_counts(counts_x: dict, counts_y: dict) -> complex:
    """⟨X⟩+i⟨Y⟩ from single-qubit counts (bitstring ending / key with 0=|0>)."""
    def exp_z(counts):
        n0 = n1 = 0
        for k, v in counts.items():
            kk = str(k).replace(" ", "")
            bit = kk[-1] if kk else "0"
            if bit == "0":
                n0 += int(v)
            else:
                n1 += int(v)
        n = n0 + n1
        if n == 0:
            return 0.0
        # measure after H (X) or Sdg+H (Y): P(0)-P(1) = ⟨obs⟩
        return (n0 - n1) / n
    return complex(exp_z(counts_x), exp_z(counts_y))


def load_settings_from_jobs(root: Path | None = None) -> list[Setting]:
    """Build Setting list from share/data job counts + meta (frozen hardware path)."""
    root = root or ROOT
    data = root / "data"
    share = root / "share"
    settings: list[Setting] = []
    # Prefer share copies; fall back to data/
    job_files = sorted(set(list(data.glob("job_*.json")) + list(share.glob("job_*.json"))))
    # Deduplicate by job_name
    seen = set()
    metas = []
    counts_all = {}
    for jf in job_files:
        info = json.loads(jf.read_text())
        name = info.get("job_name") or jf.stem
        if name in seen:
            continue
        seen.add(name)
        metas.extend(info.get("meta") or [])
        # counts
        for base in (data, share, share / "counts"):
            cp = base / f"counts_{name}.json"
            if cp.exists():
                counts_all.update(json.loads(cp.read_text()))
                break
    # Group by (kind, tau, sources_phi frozenset, split, tag) across bases
    from collections import defaultdict
    groups = defaultdict(dict)  # key -> {basis: counts}
    meta_by_id = {m["id"]: m for m in metas if "id" in m}
    for cid, counts in counts_all.items():
        m = meta_by_id.get(cid)
        if not m:
            continue
        sources = tuple(sorted(int(k) for k in (m.get("sources_phi") or {})))
        phi = 0.0
        if m.get("sources_phi"):
            # all sources share phase in our builders
            phi = float(next(iter(m["sources_phi"].values())))
        key = (m.get("kind"), float(m["tau_us"]), sources, phi, m.get("split", "train"))
        groups[key][m["basis"].upper()] = counts
    for (kind, tau, sources, phi, split), bases in groups.items():
        if "X" not in bases or "Y" not in bases:
            continue
        z = z_from_counts(bases["X"], bases["Y"])
        n = sum(bases["X"].values())
        settings.append(Setting(kind, tau, sources, phi, split, z, n))
    return settings


def run_hardware(root: Path | None = None, label: str = "hardware") -> dict:
    settings = load_settings_from_jobs(root)
    if not settings:
        raise RuntimeError("no hardware settings loaded")
    out = evaluate(settings, label)
    out.pop("_pred_k", None)
    kern = out.pop("_kern", None)
    Lhat = out.pop("_Lhat", None)
    # drift / memory note vs QDR semigroup (qualitative)
    ids = [s for s in settings if s.kind == "identity"]
    singles = [s for s in settings if s.kind == "single"]
    note = {
        "n_settings": len(settings),
        "n_identity": len(ids),
        "n_singles": len(singles),
        "qdr_semigroup_link": (
            "If H2 passes (tau-kernel beats static) and identity drift TVD is small, "
            "timed spectator pulses favor non-Markovian / memory over pure slow drift as a "
            "contributor to QDR semigroup failure; if H2 fails and identities wander, prefer drift."
        ),
    }
    if ids:
        z_ids = [s.z for s in ids]
        note["identity_mean_abs"] = float(np.mean([abs(z) for z in z_ids]))
        note["identity_std_abs"] = float(np.std([abs(z) for z in z_ids]))
    out["hardware_notes"] = note
    out["L_model"] = {
        "tau_L": None if not isinstance(Lhat, dict) else Lhat.get("tau_L"),
        "k": None if not isinstance(Lhat, dict) else Lhat.get("k"),
        "amps": (
            {str(k): [v.real, v.imag] for k, v in Lhat.get("amps", {}).items()}
            if isinstance(Lhat, dict)
            else {}
        ),
    }
    out["kernel_params"] = out.get("kernel_params") or (
        {str(j): {"a": v[0], "b": v[1], "tau": v[2]} for j, v in kern["params"].items()} if kern else {}
    )
    out["analyzed_at_et"] = datetime.now(ET).isoformat()
    out["amendment"] = AMENDMENT
    # strip non-json
    return out


def run_synthetic():
    K_star = make_K_star()
    L_star = make_L_star()
    rec_settings = simulate_world(K_star, L_star, sigma=0.02, seed=SEED)
    null_settings = simulate_world({}, {}, sigma=0.02, seed=SEED + 99)

    rec = evaluate(rec_settings, "recovery")
    pred_k = rec.pop("_pred_k")
    kern = rec.pop("_kern")
    Lhat = rec.pop("_Lhat")
    rel_err = recovery_error(pred_k, K_star)
    neigh_ok = all(abs(pred_k(j, 2.0)) > abs(pred_k(25, 2.0)) for j in (37, 44, 46))

    null = evaluate(null_settings, "null")
    null.pop("_pred_k", None)
    null.pop("_kern", None)
    null.pop("_Lhat", None)

    summary = {
        "analyzed_at_et": datetime.now(ET).isoformat(),
        "prereg": "PREREG.md",
        "script": "analyze_autocarto.py",
        "model_notes": {
            "K": "exponential memory kernel per source (3 params)",
            "L": "pair-specific; fit on L_TAU_TRAIN; H3 holds L_TAU_HELD on same L_PAIRS",
            "H1": "demodulated |K| Rayleigh+Holm on TAU_SCREEN (A1)",
            "amendment": "A1 held tau={8,20}",
        },
        "recovery": {
            **rec,
            "K_rel_fro_error": rel_err,
            "neighbor_support_ok": bool(neigh_ok),
            "recover_gate_pass": bool(rel_err < 0.45 and neigh_ok and rec["H1"]["pass"]),
        },
        "null": {
            **null,
            "false_positive_H1": bool(null["H1"]["pass"]),
            "false_positive_H2": bool(null["H2"].get("pass")),
            "false_positive_H3": bool(null["H3"].get("pass")),
            "null_gate_pass": (not null["H1"]["pass"]) and (not null["H2"].get("pass")) and (not null["H3"].get("pass")),
        },
        "L_tau_fit": Lhat.get("tau_L") if isinstance(Lhat, dict) else None,
    }
    blob = json.dumps(
        {
            "rel_err": rel_err,
            "h1": rec["H1"]["n_reject"],
            "h2": rec["H2"].get("pass"),
            "h3": rec["H3"].get("pass"),
            "null_h1": null["H1"]["pass"],
        },
        sort_keys=True,
    )
    summary["fingerprint"] = hashlib.sha256(blob.encode()).hexdigest()[:16]
    (RESULTS / "synthetic_recovery.json").write_text(json.dumps(summary, indent=2))
    (MODELS / "synthetic_kernel_recovery.json").write_text(json.dumps(rec.get("kernel_params", {}), indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--n-perm", type=int, default=None, help="override N_PERM (prereg default 2000)")
    ap.add_argument("--n-boot", type=int, default=None)
    args = ap.parse_args()
    global N_PERM, N_BOOT
    if args.n_perm:
        N_PERM = int(args.n_perm)
    if args.n_boot:
        N_BOOT = int(args.n_boot)
    if args.hardware:
        summary = run_hardware()
        outp = Path(args.out) if args.out else RESULTS / "hardware_eval.json"
        outp.write_text(json.dumps(summary, indent=2))
        print(json.dumps({
            "path": str(outp),
            "H1_pass": summary["H1"]["pass"],
            "H2_pass": summary["H2"].get("pass"),
            "H3_pass": summary["H3"].get("pass"),
            "n_train_singles": summary["n_train_singles"],
            "n_held_singles": summary["n_held_singles"],
            "n_train_pairs": summary["n_train_pairs"],
            "n_held_pairs": summary["n_held_pairs"],
        }, indent=2))
        return
    summary = run_synthetic()
    print(
        json.dumps(
            {
                "fingerprint": summary["fingerprint"],
                "K_rel_fro_error": summary["recovery"]["K_rel_fro_error"],
                "neighbor_support_ok": summary["recovery"]["neighbor_support_ok"],
                "recover_gate_pass": summary["recovery"]["recover_gate_pass"],
                "H1_pass": summary["recovery"]["H1"]["pass"],
                "H2_pass": summary["recovery"]["H2"].get("pass"),
                "H3_pass": summary["recovery"]["H3"].get("pass"),
                "null_gate_pass": summary["null"]["null_gate_pass"],
                "false_positive_H1": summary["null"]["false_positive_H1"],
                "false_positive_H2": summary["null"]["false_positive_H2"],
                "false_positive_H3": summary["null"]["false_positive_H3"],
                "path": str(RESULTS / "synthetic_recovery.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
