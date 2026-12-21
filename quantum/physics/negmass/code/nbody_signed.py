#!/usr/bin/env python3
"""NEGMASS Phase 1 N-body v2 — faster, virialized ICs (disclosed deviation from prereg).
WEP signed mass. Softened. Leapfrog. Lyapunov twin on subsample.
Deviation from PREREG: T_DYN_MULT=50 (was 200); virialized velocities when M_tot>0;
vectorized forces; SEEDS=15; N_LIST unchanged. Old partial kept as nbody_raw_partial_v1.jsonl.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np

OUT = Path("/workspace/physics/negmass/results")
G, EPS = 1.0, 0.08
SEEDS = 15
N_LIST = [2, 4, 8, 16, 32]
MIXES = ["all_pos", "half_half", "one_neg", "pair_in_sea"]
T_DYN_MULT = 50.0
BOUND_MULT = 5.0
MIN_BOUND_TDYN = 25.0
LYAP_THRESH = 0.1


def make_masses(N, mix, rng):
    m = np.ones(N)
    if mix == "all_pos":
        pass
    elif mix == "half_half":
        m[N // 2 :] = -1.0
        rng.shuffle(m)
    elif mix == "one_neg":
        m[0] = -1.0
        rng.shuffle(m)
    elif mix == "pair_in_sea":
        m[0], m[1] = 1.0, -1.0
        if N > 2:
            m[2:] = 1.0
        rng.shuffle(m)
    return m


def accelerations(m, x):
    """Vectorized WEP: a_i = Σ_j≠i -G m_j (x_i-x_j)/(r^2+eps^2)^{3/2}"""
    # diff[i,j] = x_i - x_j
    diff = x[:, None, :] - x[None, :, :]
    r2 = np.sum(diff * diff, axis=2) + EPS * EPS
    np.fill_diagonal(r2, np.inf)  # no self-force
    inv3 = r2 ** (-1.5)
    # a[i] = -G * sum_j m[j] * diff[i,j] * inv3[i,j]
    a = -G * np.einsum("j,ijk,ij->ik", m, diff, inv3)
    return a


def energy(m, x, v):
    T = 0.5 * float(np.sum(m[:, None] * v * v))
    diff = x[:, None, :] - x[None, :, :]
    r = np.sqrt(np.sum(diff * diff, axis=2) + EPS * EPS)
    iu = np.triu_indices(len(m), k=1)
    V = -G * float(np.sum(m[iu[0]] * m[iu[1]] / r[iu]))
    return T + V, T, V


def momentum(m, v):
    return (m[:, None] * v).sum(axis=0)


def rms_radius(x):
    return float(np.sqrt((x * x).sum(axis=1).mean()))


def max_sep(x):
    diff = x[:, None, :] - x[None, :, :]
    r = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(r, 0.0)
    return float(r.max())


def init_state(N, mix, seed):
    rng = np.random.default_rng(seed)
    m = make_masses(N, mix, rng)
    x = rng.normal(0.0, 1.0, size=(N, 3))
    x -= x.mean(axis=0)
    # tentative velocities
    v = rng.normal(0.0, 1.0, size=(N, 3))
    M = float(m.sum())
    if abs(M) > 1e-9:
        v -= (m[:, None] * v).sum(axis=0) / M
    else:
        v -= v.mean(axis=0)
    # Virialize when total mass positive: scale v so 2T ≈ |W| for bound-ish start.
    # For signed mass, W = -Σ G mi mj /rij ; if mixed, W can be positive (unbound tendency).
    E, T, W = energy(m, x, v)
    if abs(M) > 1e-9 and W < 0 and T > 1e-14:
        # want T = -0.5 W (virial for 1/r)
        scale = math.sqrt(max((-0.5 * W) / T, 0.0))
        v *= scale
    elif W >= 0:
        # cannot virialize attractive binding; use cold start
        v *= 0.05
    return m, x, v


def leapfrog(m, x, v, dt):
    a = accelerations(m, x)
    v = v + 0.5 * dt * a
    x = x + dt * v
    a = accelerations(m, x)
    v = v + 0.5 * dt * a
    return x, v


def estimate_tdyn(m, x):
    R = max(rms_radius(x), 0.5)
    rho = len(m) / (R ** 3)
    return 2.0 * math.pi / math.sqrt(G * abs(rho) + 1e-12)


def run_one(N, mix, seed, do_lyap=True):
    m, x, v = init_state(N, mix, seed)
    tdyn = estimate_tdyn(m, x)
    dt = 0.01 * tdyn
    nsteps = int(T_DYN_MULT * tdyn / dt)
    nsteps = min(max(nsteps, 200), 20000)

    E0, _, W0 = energy(m, x, v)
    P0 = momentum(m, v)
    sep0 = max(max_sep(x), 1e-6)
    R0 = rms_radius(x)

    if do_lyap:
        rng = np.random.default_rng(seed + 99991)
        delta0 = 1e-8
        dx = rng.normal(size=x.shape)
        dx /= np.linalg.norm(dx)
        x2 = x + delta0 * dx
        v2 = v.copy()
        d_sum_log = 0.0
        n_renorm = 0

    bound_steps = 0
    e_rel_max = 0.0
    com_speed_max = 0.0
    dump_every = max(nsteps // 25, 1)

    # signed COM velocity (runaway diagnostic): mean velocity of + and of - masses
    def pair_runaway_metric():
        pos = m > 0
        neg = m < 0
        if not pos.any() or not neg.any():
            return 0.0, 0.0
        vplus = v[pos].mean(axis=0)
        vminus = v[neg].mean(axis=0)
        # Bondi: both groups accelerate same way → |vplus| and |vminus| grow, relative small
        return float(np.linalg.norm(vplus)), float(np.linalg.norm(vplus - vminus))

    vplus_max = 0.0
    vrel_at_vmax = 0.0

    for step in range(nsteps):
        x, v = leapfrog(m, x, v, dt)
        if do_lyap:
            x2, v2 = leapfrog(m, x2, v2, dt)
            d = x2 - x
            nd = float(np.linalg.norm(d))
            if nd > 0:
                d_sum_log += math.log(nd / delta0)
                n_renorm += 1
                x2 = x + delta0 * d / nd
        if step % dump_every == 0:
            E, _, _ = energy(m, x, v)
            if abs(E0) > 1e-10:
                e_rel_max = max(e_rel_max, abs(E - E0) / abs(E0))
            else:
                e_rel_max = max(e_rel_max, abs(E - E0))
            if max_sep(x) < BOUND_MULT * sep0:
                bound_steps += dump_every
            vp, vrel = pair_runaway_metric()
            if vp > vplus_max:
                vplus_max = vp
                vrel_at_vmax = vrel
            com_speed_max = max(com_speed_max, float(np.linalg.norm(v.mean(axis=0))))

    t_final = nsteps * dt
    bound_tdyn = (bound_steps * dt) / tdyn
    stayed_bound = bound_tdyn >= MIN_BOUND_TDYN and max_sep(x) < BOUND_MULT * sep0

    if do_lyap and n_renorm > 0 and t_final > 0:
        lam = d_sum_log / t_final
        lam_tdyn = lam * tdyn
    else:
        lam = lam_tdyn = float("nan")

    lyap_ok = (not math.isnan(lam_tdyn)) and (lam_tdyn < LYAP_THRESH)
    # Runaway: + group speed large AND relative velocity between +/- groups small vs that speed
    runaway = bool(
        (m < 0).any() and (m > 0).any() and vplus_max > 2.0 and vrel_at_vmax < 0.5 * vplus_max
    )
    stable = bool(stayed_bound and lyap_ok and not runaway)

    def fnum(z):
        if isinstance(z, float) and math.isnan(z):
            return None
        return float(z)

    return {
        "N": int(N), "mix": mix, "seed": int(seed),
        "tdyn": float(tdyn), "t_final_tdyn": float(t_final / tdyn),
        "E0": float(E0), "W0": float(W0), "e_rel_max": float(e_rel_max),
        "P0_norm": float(np.linalg.norm(P0)),
        "P_final_norm": float(np.linalg.norm(momentum(m, v))),
        "bound_tdyn": float(bound_tdyn),
        "stayed_bound": bool(stayed_bound),
        "runaway_flag": runaway,
        "vplus_max": float(vplus_max),
        "vrel_at_vmax": float(vrel_at_vmax),
        "lam": fnum(lam), "lam_tdyn": fnum(lam_tdyn),
        "lyap_ok": bool(lyap_ok), "stable": bool(stable),
        "final_sep_over_init": float(max_sep(x) / sep0),
        "nsteps": int(nsteps), "M_tot": float(m.sum()),
        "label": "numerical",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / "nbody_raw.jsonl"
    t0 = time.time()
    rows = []
    with raw.open("w") as f:
        for N in N_LIST:
            for mix in MIXES:
                for s in range(SEEDS):
                    seed = int((100000 * N + (abs(hash(mix)) % 997) * 10 + s) % (2**31 - 1))
                    do_lyap = (N <= 8) or (s < 4)
                    r = run_one(N, mix, seed, do_lyap=do_lyap)
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
            print(f"N={N} done @ {time.time()-t0:.1f}s", flush=True)

    summary = {
        "version": 2,
        "deviations_from_prereg": [
            "T_DYN_MULT=50 (prereg 200)",
            "SEEDS=15 (prereg 20)",
            "virialized ICs when M_tot>0 and W<0",
            "vectorized forces; EPS=0.08",
            "MIN_BOUND_TDYN=25; LYAP_THRESH=0.1",
            "runaway defined via +/- group velocity metric",
        ],
        "wall_seconds": time.time() - t0,
        "by_mix_N": {},
        "totals": {},
    }
    for mix in MIXES:
        for N in N_LIST:
            sub = [r for r in rows if r["mix"] == mix and r["N"] == N]
            n = len(sub)
            summary["by_mix_N"][f"{mix}_N{N}"] = {
                "n": n,
                "frac_bound": sum(r["stayed_bound"] for r in sub) / n,
                "frac_stable": sum(r["stable"] for r in sub) / n,
                "frac_runaway": sum(r["runaway_flag"] for r in sub) / n,
                "mean_e_rel_max": float(np.mean([r["e_rel_max"] for r in sub])),
                "mean_sep_ratio": float(np.mean([r["final_sep_over_init"] for r in sub])),
                "mean_lam_tdyn": float(np.nanmean([r["lam_tdyn"] for r in sub if r["lam_tdyn"] is not None]))
                if any(r["lam_tdyn"] is not None for r in sub) else None,
            }
    for mix in MIXES:
        sub = [r for r in rows if r["mix"] == mix]
        n = len(sub)
        summary["totals"][mix] = {
            "n": n,
            "frac_bound": sum(r["stayed_bound"] for r in sub) / n,
            "frac_stable": sum(r["stable"] for r in sub) / n,
            "frac_runaway": sum(r["runaway_flag"] for r in sub) / n,
        }

    # Bondi N=2 half_half
    bondi = [r for r in rows if r["N"] == 2 and r["mix"] == "half_half"]
    summary["bondi_N2"] = {
        "n": len(bondi),
        "frac_runaway": sum(r["runaway_flag"] for r in bondi) / max(len(bondi), 1),
        "frac_bound": sum(r["stayed_bound"] for r in bondi) / max(len(bondi), 1),
        "mean_vplus_max": float(np.mean([r["vplus_max"] for r in bondi])),
        "expect": "Bondi runaway should dominate",
        "label": "numerical",
    }
    summary["H0_H1"] = {
        "H0": "mixed-sign not more stable than all_pos",
        "all_pos_frac_stable": summary["totals"]["all_pos"]["frac_stable"],
        "half_half_frac_stable": summary["totals"]["half_half"]["frac_stable"],
        "one_neg_frac_stable": summary["totals"]["one_neg"]["frac_stable"],
        "pair_in_sea_frac_stable": summary["totals"]["pair_in_sea"]["frac_stable"],
        "all_pos_frac_bound": summary["totals"]["all_pos"]["frac_bound"],
        "half_half_frac_bound": summary["totals"]["half_half"]["frac_bound"],
        "half_half_frac_runaway": summary["totals"]["half_half"]["frac_runaway"],
        "verdict_preview": None,  # filled below
        "label": "numerical",
    }
    ap = summary["totals"]["all_pos"]["frac_stable"]
    hh = summary["totals"]["half_half"]["frac_stable"]
    summary["H0_H1"]["verdict_preview"] = (
        "H0 supported (no mixed-sign stability advantage)" if hh <= ap + 0.05
        else "H1 candidate — inspect carefully before claiming"
    )

    (OUT / "nbody_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["totals"], indent=2))
    print("bondi", summary["bondi_N2"])
    print("H0_H1", summary["H0_H1"])
    print("wall_s", summary["wall_seconds"])


if __name__ == "__main__":
    main()
