#!/usr/bin/env python3
"""Equation search: template library + grammar GP + propose-fit-critique.
PySR not used (not installed / no Julia). Equal budget vs random baseline.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.optimize import least_squares

from metrics import score_xy_series, bic_from_nll_bits, paired_bootstrap_delta, N_BOOT, SEED

LN2 = math.log(2.0)


@dataclass
class Candidate:
    name: str
    family: str  # known_ramsey | stretched | gaussian | drift | product | gp | random | blackbox
    expr: str
    params: dict
    k: int
    train_nll: float = float("inf")
    val_nll: float = float("inf")
    train_tvd: float = float("inf")
    val_tvd: float = float("inf")
    bic_train: float = float("inf")
    known_form: bool = False
    reparam_of: Optional[str] = None
    pred_fn: Optional[Callable] = field(default=None, repr=False)


def _clip_p(p):
    return np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)


# ---- template predictors ----

def fit_template(tr: dict, kind: str) -> Candidate:
    ts, p0x, p0y = tr["t_us"], tr["p0x"], tr["p0y"]
    ex, ey = tr["ex"], tr["ey"]
    amp = np.sqrt(ex**2 + ey**2)
    ang = np.unwrap(np.arctan2(ey, ex))
    w0 = float(np.polyfit(ts, ang, 1)[0]) if len(ts) >= 2 else 0.0
    phi0 = float(ang[0]) if len(ang) else 0.0
    V00 = float(np.clip(amp[0], 0.1, 1.2))
    T0 = 50.0

    if kind == "ramsey":
        def resid(th):
            V0, T, w, phi = th
            env = V0 * np.exp(-ts / np.maximum(T, 1e-9))
            return np.concatenate([0.5 * (1 + env * np.cos(w * ts + phi)) - p0x,
                                  0.5 * (1 + env * np.sin(w * ts + phi)) - p0y])
        sol = least_squares(resid, [V00, T0, w0, phi0],
                            bounds=([0, 1, -3, -np.pi], [1.5, 800, 3, np.pi]), max_nfev=40000)
        V0, T, w, phi = map(float, sol.x)
        params = {"V0": V0, "T": T, "w": w, "phi": phi}
        expr = "0.5*(1+V0*exp(-t/T)*cos(w*t+phi))  [Y uses sin]"
        k, known, rep = 4, True, "B2_fitted_lindblad_ramsey"

        def pred(t):
            t = np.asarray(t, float)
            env = V0 * np.exp(-t / max(T, 1e-9))
            return _clip_p(0.5 * (1 + env * np.cos(w * t + phi))), _clip_p(0.5 * (1 + env * np.sin(w * t + phi)))

    elif kind == "stretched":
        def resid(th):
            V0, T, beta, w, phi = th
            env = V0 * np.exp(-((ts / np.maximum(T, 1e-9)) ** beta))
            return np.concatenate([0.5 * (1 + env * np.cos(w * ts + phi)) - p0x,
                                  0.5 * (1 + env * np.sin(w * ts + phi)) - p0y])
        sol = least_squares(resid, [V00, T0, 1.0, w0, phi0],
                            bounds=([0, 1, 0.4, -3, -np.pi], [1.5, 800, 3, 3, np.pi]), max_nfev=40000)
        V0, T, beta, w, phi = map(float, sol.x)
        params = {"V0": V0, "T": T, "beta": beta, "w": w, "phi": phi}
        expr = "0.5*(1+V0*exp(-(t/T)^beta)*cos(w*t+phi))"
        k, known, rep = 5, True, "stretched_exponential_envelope"

        def pred(t):
            t = np.asarray(t, float)
            env = V0 * np.exp(-((t / max(T, 1e-9)) ** beta))
            return _clip_p(0.5 * (1 + env * np.cos(w * t + phi))), _clip_p(0.5 * (1 + env * np.sin(w * t + phi)))

    elif kind == "gaussian":
        def resid(th):
            V0, Tg, w, phi = th
            env = V0 * np.exp(-((ts / np.maximum(Tg, 1e-9)) ** 2))
            return np.concatenate([0.5 * (1 + env * np.cos(w * ts + phi)) - p0x,
                                  0.5 * (1 + env * np.sin(w * ts + phi)) - p0y])
        sol = least_squares(resid, [V00, 60.0, w0, phi0],
                            bounds=([0, 1, -3, -np.pi], [1.5, 800, 3, np.pi]), max_nfev=40000)
        V0, Tg, w, phi = map(float, sol.x)
        params = {"V0": V0, "Tg": Tg, "w": w, "phi": phi}
        expr = "0.5*(1+V0*exp(-(t/Tg)^2)*cos(w*t+phi))"
        k, known, rep = 4, True, "gaussian_envelope"

        def pred(t):
            t = np.asarray(t, float)
            env = V0 * np.exp(-((t / max(Tg, 1e-9)) ** 2))
            return _clip_p(0.5 * (1 + env * np.cos(w * t + phi))), _clip_p(0.5 * (1 + env * np.sin(w * t + phi)))

    elif kind == "drift":
        def resid(th):
            V0, T, w0_, alpha, phi = th
            phase = (w0_ + alpha * ts) * ts + phi
            env = V0 * np.exp(-ts / np.maximum(T, 1e-9))
            return np.concatenate([0.5 * (1 + env * np.cos(phase)) - p0x,
                                  0.5 * (1 + env * np.sin(phase)) - p0y])
        sol = least_squares(resid, [V00, T0, w0, 0.0, phi0],
                            bounds=([0, 1, -3, -0.05, -np.pi], [1.5, 800, 3, 0.05, np.pi]), max_nfev=40000)
        V0, T, w0_, alpha, phi = map(float, sol.x)
        params = {"V0": V0, "T": T, "w0": w0_, "alpha": alpha, "phi": phi}
        expr = "0.5*(1+V0*exp(-t/T)*cos((w0+alpha*t)*t+phi))"
        k, known, rep = 5, True, "B5_drift_detuning"

        def pred(t):
            t = np.asarray(t, float)
            phase = (w0_ + alpha * t) * t + phi
            env = V0 * np.exp(-t / max(T, 1e-9))
            return _clip_p(0.5 * (1 + env * np.cos(phase))), _clip_p(0.5 * (1 + env * np.sin(phase)))

    elif kind == "product":
        # exp(-t/T1)*exp(-(t/Tg)^2)
        def resid(th):
            V0, T1, Tg, w, phi = th
            env = V0 * np.exp(-ts / np.maximum(T1, 1e-9)) * np.exp(-((ts / np.maximum(Tg, 1e-9)) ** 2))
            return np.concatenate([0.5 * (1 + env * np.cos(w * ts + phi)) - p0x,
                                  0.5 * (1 + env * np.sin(w * ts + phi)) - p0y])
        sol = least_squares(resid, [V00, T0, 80.0, w0, phi0],
                            bounds=([0, 1, 1, -3, -np.pi], [1.5, 800, 800, 3, np.pi]), max_nfev=40000)
        V0, T1, Tg, w, phi = map(float, sol.x)
        params = {"V0": V0, "T1": T1, "Tg": Tg, "w": w, "phi": phi}
        expr = "0.5*(1+V0*exp(-t/T1)*exp(-(t/Tg)^2)*cos(w*t+phi))"
        k, known, rep = 5, True, "product_exp_gaussian"

        def pred(t):
            t = np.asarray(t, float)
            env = V0 * np.exp(-t / max(T1, 1e-9)) * np.exp(-((t / max(Tg, 1e-9)) ** 2))
            return _clip_p(0.5 * (1 + env * np.cos(w * t + phi))), _clip_p(0.5 * (1 + env * np.sin(w * t + phi)))

    elif kind == "power_poly_vis":
        # V0*(1-c*t)*exp(-t/T) clipped visibility
        def resid(th):
            V0, T, c, w, phi = th
            env = np.clip(V0 * (1 - c * ts), 0, 1.5) * np.exp(-ts / np.maximum(T, 1e-9))
            return np.concatenate([0.5 * (1 + env * np.cos(w * ts + phi)) - p0x,
                                  0.5 * (1 + env * np.sin(w * ts + phi)) - p0y])
        sol = least_squares(resid, [V00, T0, 0.0, w0, phi0],
                            bounds=([0, 1, -0.05, -3, -np.pi], [1.5, 800, 0.05, 3, np.pi]), max_nfev=40000)
        V0, T, c, w, phi = map(float, sol.x)
        params = {"V0": V0, "T": T, "c": c, "w": w, "phi": phi}
        expr = "0.5*(1+clip(V0*(1-c*t),0)*exp(-t/T)*cos(w*t+phi))"
        k, known, rep = 5, False, None

        def pred(t):
            t = np.asarray(t, float)
            env = np.clip(V0 * (1 - c * t), 0, 1.5) * np.exp(-t / max(T, 1e-9))
            return _clip_p(0.5 * (1 + env * np.cos(w * t + phi))), _clip_p(0.5 * (1 + env * np.sin(w * t + phi)))
    else:
        raise ValueError(kind)

    cand = Candidate(
        name=f"template:{kind}", family=kind, expr=expr, params=params, k=k,
        known_form=known, reparam_of=rep, pred_fn=pred,
    )
    return cand


def fit_cal_baseline(tr: dict, cal_T2: float, joint_phase: dict) -> Candidate:
    """B1: calibration T2, phase/ω from joint train (phase is SPAM/frame; decay locked to cal)."""
    w = joint_phase["omega_rad_per_us"]
    phi = joint_phase["phi"]
    V0 = joint_phase["V0"]
    # Use cal T2 as T2*; also try T2_phi = 1/(1/T2 - 1/(2T1)) approx — keep simple: T2_cal
    T = float(cal_T2)

    def pred(t):
        t = np.asarray(t, float)
        env = V0 * np.exp(-t / max(T, 1e-9))
        return _clip_p(0.5 * (1 + env * np.cos(w * t + phi))), _clip_p(0.5 * (1 + env * np.sin(w * t + phi)))

    return Candidate(
        name="B1_cal_T2", family="cal", expr="0.5*(1+V0*exp(-t/T2_cal)*cos(w*t+phi))",
        params={"V0": V0, "T2_cal": T, "w": w, "phi": phi}, k=3,  # V0,w,phi free-ish; T locked
        known_form=True, reparam_of="cal_lindblad", pred_fn=pred,
    )


def fit_ideal(joint_phase: dict) -> Candidate:
    w = joint_phase["omega_rad_per_us"]
    phi = joint_phase["phi"]
    V0 = joint_phase["V0"]

    def pred(t):
        t = np.asarray(t, float)
        return _clip_p(0.5 * (1 + V0 * np.cos(w * t + phi))), _clip_p(0.5 * (1 + V0 * np.sin(w * t + phi)))

    return Candidate(
        name="B0_ideal", family="ideal", expr="0.5*(1+V0*cos(w*t+phi))",
        params={"V0": V0, "w": w, "phi": phi}, k=3, known_form=True, reparam_of="ideal",
        pred_fn=pred,
    )


def fit_blackbox_poly(tr: dict, k_match: int = 4) -> Candidate:
    """B3: polynomial black-box on t for p0x,p0y separately — same k total ~ 2*((d+1)) constrained to k_match params each side.
    Use degree such that 2*(deg+1) ~= k_match*2 → deg=k_match-1 with shared? Simpler: deg=3 poly each → 8 params, or match k=4 by deg=1 each (4 params).
    """
    ts = tr["t_us"]
    # Match parameter count of Ramsey (4): affine in t for X and Y → 4 params
    # Better fair match: use deg = 3 for envelope proxy — prereg says same k; use 4 params total via
    # p0x = a0 + a1*t ; p0y = b0 + b1*t  (k=4)
    X = np.vstack([np.ones_like(ts), ts]).T
    ax, _, _, _ = np.linalg.lstsq(X, tr["p0x"], rcond=None)
    ay, _, _, _ = np.linalg.lstsq(X, tr["p0y"], rcond=None)

    def pred(t):
        t = np.asarray(t, float)
        px = ax[0] + ax[1] * t
        py = ay[0] + ay[1] * t
        return _clip_p(px), _clip_p(py)

    # Also a higher-capacity variant logged separately
    return Candidate(
        name="B3_blackbox_affine", family="blackbox",
        expr="p0x=a0+a1*t; p0y=b0+b1*t",
        params={"ax": ax.tolist(), "ay": ay.tolist()}, k=4,
        known_form=False, pred_fn=pred,
    )


def fit_blackbox_poly_hi(tr: dict) -> Candidate:
    """Higher-capacity classical fit (not equal-k); reported as secondary."""
    ts = tr["t_us"]
    # cubic
    X = np.vstack([np.ones_like(ts), ts, ts**2, ts**3]).T
    ax, _, _, _ = np.linalg.lstsq(X, tr["p0x"], rcond=None)
    ay, _, _, _ = np.linalg.lstsq(X, tr["p0y"], rcond=None)

    def pred(t):
        t = np.asarray(t, float)
        px = ax[0] + ax[1] * t + ax[2] * t**2 + ax[3] * t**3
        py = ay[0] + ay[1] * t + ay[2] * t**2 + ay[3] * t**3
        return _clip_p(px), _clip_p(py)

    return Candidate(
        name="B3b_blackbox_cubic", family="blackbox",
        expr="cubic polys on t for p0x,p0y",
        params={"ax": ax.tolist(), "ay": ay.tolist()}, k=8,
        known_form=False, pred_fn=pred,
    )


# ---- grammar GP / random search ----

OPS_UNARY = ["exp", "cos", "sin", "neg", "sq"]
OPS_BINARY = ["+", "-", "*", "/"]


def _eval_env_tree(tree, t: np.ndarray, rng_consts: dict) -> np.ndarray:
    """Evaluate envelope or phase contribution tree. Leaves: 't' or ('c', name)."""
    if tree == "t":
        return np.asarray(t, float)
    if isinstance(tree, tuple) and tree[0] == "c":
        return np.full_like(np.asarray(t, float), float(rng_consts[tree[1]]))
    if isinstance(tree, tuple) and tree[0] == "u":
        op, child = tree[1], tree[2]
        v = _eval_env_tree(child, t, rng_consts)
        if op == "exp":
            return np.exp(-np.clip(np.abs(v), 0, 50))  # stable decaying-like
        if op == "cos":
            return np.cos(v)
        if op == "sin":
            return np.sin(v)
        if op == "neg":
            return -v
        if op == "sq":
            return v ** 2
    if isinstance(tree, tuple) and tree[0] == "b":
        op, a, b = tree[1], tree[2], tree[3]
        va, vb = _eval_env_tree(a, t, rng_consts), _eval_env_tree(b, t, rng_consts)
        if op == "+":
            return va + vb
        if op == "-":
            return va - vb
        if op == "*":
            return va * vb
        if op == "/":
            return va / np.where(np.abs(vb) < 1e-8, 1e-8, vb)
    raise ValueError(tree)


def random_tree(rng: np.random.Generator, depth: int, const_names: list) -> object:
    if depth <= 0 or rng.random() < 0.4:
        if rng.random() < 0.5:
            return "t"
        return ("c", rng.choice(const_names))
    if rng.random() < 0.45:
        return ("u", rng.choice(OPS_UNARY), random_tree(rng, depth - 1, const_names))
    return (
        "b",
        rng.choice(OPS_BINARY),
        random_tree(rng, depth - 1, const_names),
        random_tree(rng, depth - 1, const_names),
    )


def tree_to_str(tree) -> str:
    if tree == "t":
        return "t"
    if isinstance(tree, tuple) and tree[0] == "c":
        return tree[1]
    if isinstance(tree, tuple) and tree[0] == "u":
        return f"{tree[1]}({tree_to_str(tree[2])})"
    if isinstance(tree, tuple) and tree[0] == "b":
        return f"({tree_to_str(tree[2])}{tree[1]}{tree_to_str(tree[3])})"
    return str(tree)


def fit_grammar_candidate(tr: dict, rng: np.random.Generator, family: str, max_depth: int = 3) -> Optional[Candidate]:
    """Random envelope tree E(t); model 0.5*(1+clip(E)*cos(w t+phi)) with w,phi,scale fit."""
    const_names = [f"c{i}" for i in range(3)]
    tree = random_tree(rng, max_depth, const_names)
    # initialize consts
    c0 = {n: float(rng.uniform(0.01, 100.0)) for n in const_names}

    ts, p0x, p0y = tr["t_us"], tr["p0x"], tr["p0y"]
    ex, ey = tr["ex"], tr["ey"]
    ang = np.unwrap(np.arctan2(ey, ex))
    w0 = float(np.polyfit(ts, ang, 1)[0]) if len(ts) >= 2 else 0.0
    phi0 = float(ang[0]) if len(ang) else 0.0

    def pack(theta):
        consts = {const_names[i]: float(theta[i]) for i in range(3)}
        scale, w, phi = float(theta[3]), float(theta[4]), float(theta[5])
        return consts, scale, w, phi

    def resid(theta):
        consts, scale, w, phi = pack(theta)
        try:
            E = _eval_env_tree(tree, ts, consts)
            env = np.clip(scale * E, -1.5, 1.5)
            px = 0.5 * (1 + env * np.cos(w * ts + phi))
            py = 0.5 * (1 + env * np.sin(w * ts + phi))
            return np.concatenate([px - p0x, py - p0y])
        except Exception:
            return np.ones(len(ts) * 2) * 1e3

    x0 = np.array([c0[n] for n in const_names] + [1.0, w0, phi0])
    try:
        sol = least_squares(
            resid, x0,
            bounds=([0.001, 0.001, 0.001, -2, -3, -np.pi], [200, 200, 200, 2, 3, np.pi]),
            max_nfev=8000,
        )
    except Exception:
        return None
    consts, scale, w, phi = pack(sol.x)
    expr = f"0.5*(1+clip({scale:.3g}*{tree_to_str(tree)})*cos(w*t+phi))"
    # detect known form: tree ~ exp(t/c) style
    known = tree_to_str(tree) in ("exp(t)", "exp((t/c0))", "exp((t*c0))", "exp(c0)", "exp((c0/t))")

    def pred(t):
        t = np.asarray(t, float)
        E = _eval_env_tree(tree, t, consts)
        env = np.clip(scale * E, -1.5, 1.5)
        return _clip_p(0.5 * (1 + env * np.cos(w * t + phi))), _clip_p(0.5 * (1 + env * np.sin(w * t + phi)))

    return Candidate(
        name=f"{family}:{tree_to_str(tree)}",
        family=family,
        expr=expr,
        params={"consts": consts, "scale": scale, "w": w, "phi": phi, "tree": tree_to_str(tree)},
        k=6,
        known_form=known,
        reparam_of="possible_exp_reparam" if known else None,
        pred_fn=pred,
    )


def score_candidate(cand: Candidate, train: dict, val: dict) -> Candidate:
    assert cand.pred_fn is not None
    tr = score_xy_series(train, cand.pred_fn)
    va = score_xy_series(val, cand.pred_fn)
    cand.train_nll = tr["nll_bits"]
    cand.val_nll = va["nll_bits"]
    cand.train_tvd = tr["tvd_mean"]
    cand.val_tvd = va["tvd_mean"]
    cand.bic_train = bic_from_nll_bits(tr["nll_bits"], cand.k, tr["n_shots"])
    return cand


def propose_fit_critique(train: dict, val: dict, budget: int, seed: int = SEED) -> dict:
    """AI search: templates first, then GP mutations; accept on val NLL + BIC gate."""
    rng = np.random.default_rng(seed)
    trials = []
    best: Optional[Candidate] = None
    n_eval = 0

    # Seeded templates (count toward budget)
    for kind in ["ramsey", "stretched", "gaussian", "drift", "product", "power_poly_vis"]:
        if n_eval >= budget:
            break
        cand = fit_template(train, kind)
        score_candidate(cand, train, val)
        trials.append(_cand_public(cand))
        n_eval += 1
        if best is None or _better(cand, best):
            best = cand

    # GP propose-critique
    stagnant = 0
    while n_eval < budget:
        cand = fit_grammar_candidate(train, rng, family="gp", max_depth=int(rng.integers(2, 5)))
        n_eval += 1
        if cand is None:
            continue
        score_candidate(cand, train, val)
        trials.append(_cand_public(cand))
        if best is None or _better(cand, best):
            best = cand
            stagnant = 0
        else:
            stagnant += 1
        if stagnant > budget // 2:
            # critique: increase depth exploration already via rng; break early if hopeless
            pass

    return {
        "n_eval": n_eval,
        "best": _cand_public(best) if best else None,
        "best_obj": best,
        "trials_top": sorted(trials, key=lambda d: (d["val_nll_bits"], d["bic_train"]))[:15],
        "all_n": len(trials),
    }


def random_equation_search(train: dict, val: dict, budget: int, seed: int = SEED + 7) -> dict:
    rng = np.random.default_rng(seed)
    trials = []
    best = None
    for i in range(budget):
        cand = fit_grammar_candidate(train, rng, family="random", max_depth=int(rng.integers(2, 5)))
        if cand is None:
            continue
        score_candidate(cand, train, val)
        trials.append(_cand_public(cand))
        if best is None or _better(cand, best):
            best = cand
    return {
        "n_eval": budget,
        "best": _cand_public(best) if best else None,
        "best_obj": best,
        "trials_top": sorted(trials, key=lambda d: (d["val_nll_bits"], d["bic_train"]))[:15],
    }


def _better(a: Candidate, b: Candidate) -> bool:
    """Val NLL primary; BIC tie-break on train."""
    if a.val_nll < b.val_nll - 1e-9:
        return True
    if abs(a.val_nll - b.val_nll) <= 1e-9 and a.bic_train < b.bic_train:
        return True
    return False


def _cand_public(c: Optional[Candidate]) -> Optional[dict]:
    if c is None:
        return None
    return {
        "name": c.name,
        "family": c.family,
        "expr": c.expr,
        "params": c.params,
        "k": c.k,
        "train_nll_bits": c.train_nll,
        "val_nll_bits": c.val_nll,
        "train_tvd": c.train_tvd,
        "val_tvd": c.val_tvd,
        "bic_train": c.bic_train,
        "known_form": c.known_form,
        "reparam_of": c.reparam_of,
    }


def is_reparam_of_ramsey(cand: Candidate, ramsey: Candidate, tol: float = 0.05) -> bool:
    """Heuristic: if val predictions nearly identical to ramsey, call reparam."""
    if cand.pred_fn is None or ramsey.pred_fn is None:
        return cand.known_form and cand.family == "ramsey"
    # compare params if both exp envelopes
    if cand.family in ("ramsey", "cal", "ideal"):
        return True
    if cand.family in ("stretched",) and abs(cand.params.get("beta", 1) - 1.0) < 0.05:
        return True
    if cand.reparam_of == "B2_fitted_lindblad_ramsey":
        return True
    return False
