
"""Exact (classical) analysis of the 1D G-C proton double well: reference grid vs qubit-sized truncations.
Run: python3 code/exact_analysis.py   (writes results/exact_results.json and plots/*.png)"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dna_model import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS = os.path.join(BASE, "plots"); RES = os.path.join(BASE, "results")
os.makedirs(PLOTS, exist_ok=True); os.makedirs(RES, exist_ok=True)

QC = minimize_scalar(lambda q: float(V(q)), bounds=(-4, -1.5), method="bounded").x
QT = minimize_scalar(lambda q: float(V(q)), bounds=(1.0, 3.5), method="bounded").x
QB = -minimize_scalar(lambda q: -float(V(q)), bounds=(-1.5, 1.5), method="bounded").x
V0 = float(V(QC))
DOM = (-5.0, 4.0)          # ASSUMED domain for the small position grids (covers both wells)
REF_N, REF_DOM = 2048, (-6.0, 6.0)
kT = KB_EH * T_BIO
out = {"geometry": {"q_canonical_min": QC, "q_tautomer_min": QT, "q_barrier_top": QB,
                    "Ef_eV": (float(V(QB)) - V0) * EH2EV, "Er_eV": (float(V(QB)) - float(V(QT))) * EH2EV,
                    "dE_eV": (float(V(QT)) - V0) * EH2EV}}

def spectrum(H, dq, q, k=None):
    if k is None:
        E, psi = la.eigh(H)
    else:
        E, psi = la.eigh(H, subset_by_index=[0, k - 1])
    return E, psi / np.sqrt(dq)

def p_right_states(psi, q, dq):
    return np.sum(psi[q > QB, :] ** 2, axis=0) * dq

def thermal_fraction(E, Pr, T=T_BIO):
    w = np.exp(-(E - E[0]) / (KB_EH * T)); w /= w.sum()
    return float(np.sum(w * Pr))

def doublet(E, psi, H, q, dq, Pr):
    """Near-resonant pair: the tautomer ground state and the canonical-localised state closest to it in energy.
    Returns gap, tunnel coupling (half splitting at resonance) from the position-localised basis."""
    it = int([i for i in range(len(E)) if Pr[i] > 0.5][0])
    ic = int(min([i for i in range(len(E)) if Pr[i] <= 0.5], key=lambda i: abs(E[i] - E[it])))
    S = psi[:, [ic, it]]
    X = S.T @ (S * q[:, None]) * dq
    _, U = la.eigh(X); L = S @ U
    Hl = L.T @ (H @ L) * dq
    return {"taut_state_index": it, "partner_index": ic,
            "gap_eV": float(abs(E[it] - E[ic]) * EH2EV),
            "tunnel_coupling_eV": float(abs(Hl[0, 1]) * EH2EV),
            "resonant_splitting_2coupling_eV": float(2 * abs(Hl[0, 1]) * EH2EV),
            "detuning_eV": float(abs(Hl[1, 1] - Hl[0, 0]) * EH2EV)}, L

# ---------------- reference ----------------
q, dq, H = hamiltonian(REF_N, *REF_DOM)
E, psi = spectrum(H, dq, q, k=200)
Pr = p_right_states(psi, q, dq)
dbl, L = doublet(E, psi, H, q, dq, Pr)
ref = {"n_points": REF_N, "domain": REF_DOM,
       "levels_eV_above_canonical_min": ((E[:12] - V0) * EH2EV).tolist(),
       "p_right_per_state": Pr[:12].tolist(),
       "E0_eV": float((E[0] - V0) * EH2EV),
       "doublet": dbl,
       "thermal_tautomer_fraction_298K": thermal_fraction(E, Pr),
       "ground_state_p_right": float(Pr[0])}
gap = abs(E[dbl["taut_state_index"]] - E[dbl["partner_index"]])
ref["doublet"]["swap_period_fs_2pi_over_gap"] = float(2 * np.pi / gap * AU_TIME_S * 1e15)
ref["doublet"]["max_transfer_probability"] = float(4 * dbl["tunnel_coupling_eV"] ** 2 /
                                                   (dbl["detuning_eV"] ** 2 + 4 * dbl["tunnel_coupling_eV"] ** 2))
# classical comparison
ref["classical_boltzmann_exp_minus_dE_over_kT"] = float(np.exp(-(float(V(QT)) - V0) / kT))
# ZPE-corrected classical: well zero points from harmonic frequencies
h = 1e-4
curv = lambda x: float((V(x + h) - 2 * V(x) + V(x - h)) / h ** 2)
wc = np.sqrt(curv(QC) / M_P); wt = np.sqrt(curv(QT) / M_P)
ref["harmonic_omega_canonical_au"] = float(wc); ref["harmonic_omega_tautomer_au"] = float(wt)
dEzpe = (float(V(QT)) - V0) + 0.5 * (wt - wc)
ref["classical_ZPE_corrected"] = float(np.exp(-dEzpe / kT))
# thermal curve
Ts = np.linspace(20, 400, 39)
ref["thermal_curve"] = {"T": Ts.tolist(), "P": [thermal_fraction(E, Pr, T) for T in Ts]}
out["reference"] = ref

# ---------------- initial state: canonical-well ground wavepacket (harmonic approx, ASSUMED preparation) ----------------
sig = 1 / np.sqrt(M_P * wc)
def wavepacket(q):
    g = np.exp(-(q - QC) ** 2 / (4 * sig ** 2)); return g / np.sqrt(np.sum(g ** 2))
out["initial_state"] = {"type": "harmonic ground state of canonical well (Gaussian)", "sigma_a0": float(sig)}

def dynamics(E, psi, q, dq, c0, ts):
    """c0: coefficients in eigenbasis. returns P_right(t) and states vs t (for fidelity)."""
    ph = np.exp(-1j * np.outer(ts, E))
    states = (psi @ (ph * c0[None, :]).T)        # (npts, nt)
    P = np.sum(np.abs(states[q > QB, :]) ** 2, axis=0) * dq
    return P, states

T_MAX_FS = 8000.0
ts_fs = np.linspace(0, T_MAX_FS, 801)
ts = ts_fs * 1e-15 / AU_TIME_S

g = wavepacket(q)
c0 = psi.T @ g * np.sqrt(dq)  # psi already /sqrt(dq): <n|g> = sum psi*sqrt(dq) * g*sqrt(dq)
c0 = (psi * np.sqrt(dq)).T @ (g)
P_ref, st_ref = dynamics(E, psi, q, dq, c0, ts)
ref["wavepacket_norm_in_200_states"] = float(np.sum(c0 ** 2))
ref["wavepacket_p_right_max"] = float(P_ref.max()); ref["wavepacket_p_right_time_avg"] = float(P_ref.mean())
# dynamics from the left-localised member of the resonant doublet
cL = (psi * np.sqrt(dq)).T @ (L[:, 0] * np.sqrt(dq))
P_dbl, _ = dynamics(E, psi, q, dq, cL, ts)
ref["doublet_left_p_right_min"] = float(P_dbl.min()); ref["doublet_left_p_right_max"] = float(P_dbl.max())

# ---------------- truncations ----------------
trunc = {}
curves = {}
# (a) position grids
for nq in [2, 3, 4, 5, 6, 7, 8]:
    n = 2 ** nq
    q2, dq2, H2 = hamiltonian(n, *DOM)
    E2, p2 = spectrum(H2, dq2, q2)
    Pr2 = p_right_states(p2, q2, dq2)
    d2, _ = doublet(E2, p2, H2, q2, dq2, Pr2)
    g2 = wavepacket(q2)
    c2 = (p2 * np.sqrt(dq2)).T @ g2
    P2, _ = dynamics(E2, p2, q2, dq2, c2, ts)
    key = f"grid_{nq}q_{n}pts"
    trunc[key] = {"n_qubits": nq, "n_points": n, "domain": DOM, "dq": float(dq2),
                  "grid_q": q2.tolist(),
                  "E0_eV": float((E2[0] - V0) * EH2EV),
                  "levels_eV": ((E2[:8] - V0) * EH2EV).tolist(),
                  "p_right_per_state": Pr2[:8].tolist(),
                  "doublet": d2,
                  "thermal_tautomer_fraction_298K": thermal_fraction(E2, Pr2),
                  "wavepacket_p_right_max": float(P2.max()), "wavepacket_p_right_time_avg": float(P2.mean())}
    curves[key] = P2
# (b) eigenstate truncations: lowest k eigenstates of the reference, projected dynamics
Pn = psi * np.sqrt(dq)  # orthonormal columns
for nq in [2, 3, 4]:
    k = 2 ** nq
    Ek, pk = E[:k], psi[:, :k]
    Prk = Pr[:k]
    ck = c0[:k]
    # dynamics within subspace (renormalise initial projection)
    P, _ = dynamics(Ek, pk, q, dq, ck, ts)
    key = f"eigen_{nq}q_lowest{k}"
    has_t = bool(np.any(Prk > 0.5))
    dd = None
    if has_t:
        dd, _ = doublet(Ek, pk, H, q, dq, Prk)
        # coupling from localised basis
        S = pk[:, [dd["partner_index"], dd["taut_state_index"]]]
        X = S.T @ (S * q[:, None]) * dq
        _, U = la.eigh(X); LL = S @ U
    trunc[key] = {"n_qubits": nq, "k_states": k, "contains_tautomer_ground_state": has_t,
                  "projection_of_initial_wavepacket": float(np.sum(ck ** 2)),
                  "doublet": dd,
                  "thermal_tautomer_fraction_298K": thermal_fraction(Ek, Prk),
                  "wavepacket_p_right_max": float(P.max()), "wavepacket_p_right_time_avg": float(P.mean())}
    curves[key] = P
out["truncations"] = trunc
out["assumed"] = {"small_grid_domain": DOM, "reference_domain": REF_DOM,
                  "dividing_surface": "barrier top q_b (paper uses a dividing surface at the transition state)",
                  "initial_state": "harmonic ground-state Gaussian in canonical well"}

with open(os.path.join(RES, "exact_results.json"), "w") as f:
    json.dump(out, f, indent=1)
np.savez(os.path.join(RES, "dynamics_curves.npz"), ts_fs=ts_fs, P_ref=P_ref, P_dbl=P_dbl, **curves)

# ---------------- plots ----------------
# 1 potential + levels
fig, ax = plt.subplots(figsize=(7, 4.5))
qq = np.linspace(-5, 4, 600)
ax.plot(qq, (V(qq) - V0) * EH2EV, "k", lw=2, label="back-to-back Morse (Eq. 12)")
for n in range(10):
    col = "tab:red" if Pr[n] > 0.5 else "tab:blue"
    e = (E[n] - V0) * EH2EV
    ax.hlines(e, -4.8, 3.8, color=col, lw=0.8)
    dens = psi[:, n] ** 2; dens = dens / dens.max() * 0.06
    ax.plot(q, e + dens, color=col, lw=0.8)
ax.axvline(QB, ls=":", color="gray", label=f"barrier top q={QB:.2f}")
ax.set_ylim(-0.05, 0.95); ax.set_xlim(-5, 4)
ax.set_xlabel("proton reaction coordinate q (bohr)"); ax.set_ylabel("energy above canonical min (eV)")
ax.set_title("G–C proton double well: blue = canonical-localised, red = tautomer-localised")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "potential_levels.png"), dpi=130); plt.close(fig)

# 2 dynamics
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
axs[0].plot(ts_fs, P_ref, "k", lw=2, label="reference grid (2048 pts)")
for key in ["grid_2q_4pts", "grid_3q_8pts", "eigen_2q_lowest4", "eigen_3q_lowest8"]:
    axs[0].plot(ts_fs, curves[key], label=key, lw=1)
axs[0].set_xlabel("time (fs)"); axs[0].set_ylabel("P(tautomer side)")
axs[0].set_title("Canonical-well wavepacket → tautomer side"); axs[0].legend(fontsize=8)
axs[1].plot(ts_fs, P_dbl, "tab:red")
axs[1].set_xlabel("time (fs)"); axs[1].set_ylabel("P(tautomer side)")
axs[1].set_title("Start: left-localised member of resonant doublet (states 5,6)")
fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "dynamics.png"), dpi=130); plt.close(fig)

# 3 thermal
fig, ax = plt.subplots(figsize=(6.5, 4.2))
Tc = np.array(ref["thermal_curve"]["T"])
ax.semilogy(Tc, ref["thermal_curve"]["P"], "k", label="closed-system Boltzmann, reference grid")
ax.semilogy(Tc, np.exp(-(float(V(QT)) - V0) / (KB_EH * Tc)), "--", label="classical exp(-ΔE/kT)")
ax.axhline(1.73e-4, color="tab:red", ls=":", label="Slocombe et al. 2022 open-system: 1.73e-4")
for key, m in [("grid_2q_4pts", "o"), ("grid_3q_8pts", "s"), ("eigen_2q_lowest4", "^"), ("eigen_3q_lowest8", "d")]:
    ax.semilogy([298.15], [trunc[key]["thermal_tautomer_fraction_298K"]], m, ms=8, label=key)
ax.set_xlabel("T (K)"); ax.set_ylabel("equilibrium tautomer fraction"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "thermal_fraction.png"), dpi=130); plt.close(fig)

# 4 truncation convergence
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
ns = [2 ** n for n in [2, 3, 4, 5, 6, 7, 8]]
axs[0].loglog(ns, [trunc[f"grid_{n}q_{2**n}pts"]["thermal_tautomer_fraction_298K"] for n in [2,3,4,5,6,7,8]], "o-", label="position grid")
axs[0].axhline(ref["thermal_tautomer_fraction_298K"], color="k", ls="--", label="reference")
axs[0].semilogy([4, 8, 16], [trunc[f"eigen_{n}q_lowest{2**n}"]["thermal_tautomer_fraction_298K"] for n in [2,3,4]], "s", label="lowest-k eigenstates")
axs[0].set_xlabel("basis size"); axs[0].set_ylabel("thermal tautomer fraction 298 K"); axs[0].legend(fontsize=8)
axs[1].loglog(ns, [trunc[f"grid_{n}q_{2**n}pts"]["doublet"]["gap_eV"] for n in [2,3,4,5,6,7,8]], "o-", label="doublet gap, position grid")
axs[1].loglog(ns, [trunc[f"grid_{n}q_{2**n}pts"]["doublet"]["tunnel_coupling_eV"] for n in [2,3,4,5,6,7,8]], "^-", label="tunnel coupling, position grid")
axs[1].axhline(dbl["gap_eV"], color="k", ls="--", label="ref gap"); axs[1].axhline(dbl["tunnel_coupling_eV"], color="gray", ls=":", label="ref coupling")
axs[1].set_xlabel("grid points"); axs[1].set_ylabel("eV"); axs[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(PLOTS, "truncation_convergence.png"), dpi=130); plt.close(fig)

print(json.dumps({"geometry": out["geometry"], "reference": {k: v for k, v in ref.items() if k not in ("thermal_curve",)}}, indent=1))
for k, v in trunc.items():
    print(k, json.dumps({kk: vv for kk, vv in v.items() if kk not in ("grid_q", "levels_eV", "p_right_per_state")}))
