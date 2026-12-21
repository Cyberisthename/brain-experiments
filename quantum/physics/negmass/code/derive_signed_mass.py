#!/usr/bin/env python3
"""NEGMASS Phase 1 — analytic derivations (classical).
Labels every claim. No QPU. Writes results/derivation.json.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

OUT = Path("/workspace/physics/negmass/results/derivation.json")
G = 1.0


def force_on(i_inertial, i_passive, j_active, r_vec, r):
    """F_on_i = -G * m_passive_i * m_active_j * r_hat / r^2
    a_i = F / m_inertial_i
    Convention: r_vec = x_i - x_j, r = |r_vec|.
    Attractive for positive passive*active (force toward j).
    """
    # Force on i due to j: direction -r_hat if m_p*m_a > 0 (attraction)
    if r < 1e-12:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    scale = -G * i_passive * j_active / (r * r * r)  # times r_vec = force
    F = (scale * r_vec[0], scale * r_vec[1], scale * r_vec[2])
    if abs(i_inertial) < 1e-30:
        a = (float("inf"),) * 3
    else:
        a = (F[0] / i_inertial, F[1] / i_inertial, F[2] / i_inertial)
    return F, a


def two_body_acceleration_table():
    """All sign combos for inertial/passive/active of two bodies of |m|=1.
    Weak equivalence: mi=mp=ma for each body (Bondi case).
    Also explore non-WEP splits.
    """
    rows = []
    # WEP cases: each body has single signed mass
    for s1 in (+1, -1):
        for s2 in (+1, -1):
            # place 1 at 0, 2 at (1,0,0); r_vec for body1 = x1-x2 = (-1,0,0)
            r_vec_1 = (-1.0, 0.0, 0.0)
            r = 1.0
            F1, a1 = force_on(s1, s1, s2, r_vec_1, r)
            r_vec_2 = (1.0, 0.0, 0.0)
            F2, a2 = force_on(s2, s2, s1, r_vec_2, r)
            # Runaway diagnostic: both accelerate in same lab direction?
            same_dir = (a1[0] * a2[0] > 0) and abs(a1[0]) > 1e-12 and abs(a2[0]) > 1e-12
            # Relative accel of 1 toward 2: a1_x - a2_x; negative means closing if 1 left of 2? 
            # body1 at 0, body2 at 1: closing if a1>0 and/or a2<0
            closing = a1[0] > 0 and a2[0] < 0
            separating = a1[0] < 0 and a2[0] > 0
            rows.append({
                "m1": s1, "m2": s2,
                "a1_x": a1[0], "a2_x": a2[0],
                "F1_x": F1[0], "F2_x": F2[0],
                "same_direction_accel": same_dir,
                "closing": closing,
                "separating": separating,
                "bondi_runaway": same_dir and s1 * s2 < 0,
                "label": "derived",
            })
    return rows


def conservation_identities():
    """With WEP (mi=mp=ma=m signed):
    F12 = -G m1 m2 r_hat_12 / r^2  (force ON 1 FROM 2)
    F21 = -G m2 m1 r_hat_21 / r^2 = -F12   so action-reaction holds for the FORCES
    but a1 = F12/m1, a2 = F21/m2 = -F12/m2
    so m1 a1 + m2 a2 = F12 - F12 = 0  → dP/dt = 0 with P = m1 v1 + m2 v2
    Energy: T = Σ ½ m_i |v_i|^2  (can be negative if m_i < 0)
    V = -G m1 m2 / r   (positive if m1 m2 < 0)
    d/dt(T+V)=0 formally.
    For Bondi ±m: T grows positive for +m and more-negative for -m; V → +∞ as they separate
    while chasing — actually for runaway they maintain roughly fixed separation while accelerating.
    """
    return {
        "momentum": "P = Σ m_i v_i conserved because F_ij = -F_ji even for signed m (WEP).",
        "energy": "E = Σ ½ m_i v_i² - Σ_{i<j} G m_i m_j / r_ij  formally conserved; T can be negative.",
        "bondi_energy_note": (
            "For equal ±m runaway at fixed separation d: V = +G m²/d constant; "
            "both |v| grow → T_+ = +½ m v² grows, T_- = -½ m v² falls; sum T = 0 always "
            "if |v+|≈|v-|. So E stays ≈ +G m²/d. No contradiction with formal conservation; "
            "the 'free lunch' is that negative inertial mass converts force into opposite-sense KE."
        ),
        "label": "derived",
    }


def poisson_negative_density():
    return {
        "newtonian_limit": "∇²Φ = 4π G ρ, with ρ allowed negative → Φ has opposite curvature.",
        "force_on_test_mass": "a = -∇Φ for positive inertial/passive test mass.",
        "negative_point_mass": "Φ = -G(-|M|)/r = +G|M|/r  → repulsive for + test masses.",
        "label": "derived (Newtonian limit of GR with signed ρ, weak field).",
    }


def schwarzschild_negative_M():
    """M < 0 Schwarzschild: metric f = 1 - 2GM/(c²r) = 1 + 2G|M|/(c²r) > 1 for all r>0.
    No horizon. Curvature singularity at r=0 is naked. Radial geodesic effective potential
    repulsive for timelike observers (standard textbook result).
    """
    return {
        "horizon": "none (naked singularity)",
        "g_tt_factor": "1 + 2G|M|/(c² r) > 1 ∀ r>0",
        "geodesics": "repulsive for positive-energy timelike test particles",
        "energy_conditions": {
            "WEC": "violated (ρ < 0)",
            "NEC": "violated if ρ+p < 0 (true for dust p=0, ρ<0)",
            "SEC": "violated",
            "DEC": "violated",
        },
        "label": "literature / derived (standard GR)",
    }


def non_wep_split_summary():
    """If inertial, passive, active can differ in sign independently (8 cases per body → many),
    exotic behaviours appear (e.g. passive ≠ active breaks Newton's 3rd law).
    We record that Bondi/Forward/Farnes almost always assume WEP: mi=mp=ma.
    Alpha-g constrains antimatter's passive gravitational mass vs Earth active mass ≈ positive.
    """
    cases = []
    # Body A fixed positive WEP mass +1 at origin as source; vary test mass signs
    for mi, mp in [(+1, +1), (+1, -1), (-1, +1), (-1, -1)]:
        # active of source = +1
        r_vec = (1.0, 0.0, 0.0)  # test at x=1, source at 0 → r_vec = x_test - x_source
        F, a = force_on(mi, mp, +1.0, r_vec, 1.0)
        cases.append({
            "test_inertial": mi, "test_passive": mp, "source_active": +1,
            "a_x": a[0],
            "interpretation": (
                "falls toward source" if a[0] < 0 else
                "accelerates away" if a[0] > 0 else "null"
            ),
        })
    return {
        "note": "Non-WEP splits break F_ij=-F_ji unless active/passive paired carefully. "
                "Literature (Bondi) and this lab's N-body use WEP: mi=mp=ma=m_signed.",
        "test_particle_in_positive_field": cases,
        "alpha_g_implication": (
            "Alpha-g finds antihydrogen passive gravitational response to Earth is positive "
            "(falls down). Rules out antimatter as negative-passive-mass under Earth gravity."
        ),
        "label": "derived + literature",
    }


def measurable_signature_candidates():
    """Pre-registered candidates with honesty labels."""
    return [
        {
            "id": "runaway_pair_accel",
            "prediction": "Isolated ±m pair accelerates at a = G|m|/d² with fixed separation.",
            "in_standard_model": False,
            "already_known": True,
            "already_excluded": (
                "No laboratory ±m pairs known; cosmological bulk runaway of galaxies "
                "at ~c excluded by Hubble–Lemaître flow (Socas-Navarro 2019)."
            ),
            "verdict": "already known (Bondi); cosmologically excluded at galactic scale",
            "claim_label": "literature",
        },
        {
            "id": "lensing_sign_flip",
            "prediction": "Negative-mass lens diverges light (concave); produces demagnification / "
                          "opposite shear relative to positive lens of equal |M|.",
            "in_standard_model": False,
            "already_known": True,
            "already_excluded": (
                "Strong/weak lensing surveys (e.g. HST, DES, KiDS) show positive-mass "
                "lensing consistent with baryons+DM; a dominant negative-mass lens population "
                "is constrained. Not a total exclusion of rare exotic objects, but no detection."
            ),
            "verdict": "already known theoretically; no positive detection; population excluded",
            "claim_label": "literature / speculation (population bound)",
        },
        {
            "id": "cosmo_bulk_runaway",
            "prediction": "Mixed ± galaxies accelerate randomly toward ~c (Socas-Navarro).",
            "in_standard_model": False,
            "already_known": True,
            "already_excluded": True,
            "verdict": "already excluded by redshift–distance relation",
            "claim_label": "literature",
        },
        {
            "id": "alpha_g_antimatter",
            "prediction": "If antimatter = negative gravitational mass, antihydrogen falls UP.",
            "in_standard_model": False,
            "already_known": True,
            "already_excluded": True,
            "verdict": "EXCLUDED by Alpha-g 2023 (falls DOWN, a≈0.75g)",
            "claim_label": "literature (experiment)",
        },
        {
            "id": "lab_plummer_stable_mixed",
            "prediction": "Some mixed-sign N-body configs remain Lyapunov-stable >50 Tdyn.",
            "in_standard_model": False,
            "already_known": "partially (literature expects runaway dominance)",
            "already_excluded": False,
            "verdict": "THIS LAB'S NUMERICAL QUESTION (see nbody results)",
            "claim_label": "numerical (to be filled)",
        },
    ]


def main():
    out = {
        "wep_two_body_table": two_body_acceleration_table(),
        "conservation": conservation_identities(),
        "poisson": poisson_negative_density(),
        "schwarzschild_M_neg": schwarzschild_negative_M(),
        "non_wep": non_wep_split_summary(),
        "signatures": measurable_signature_candidates(),
        "phase2_note": (
            "Any QPU simulation of a signed-mass Hamiltonian tests the MODEL, "
            "not the existence of negative mass in nature."
        ),
    }
    # Sanity: Bondi ± case
    bondi = [r for r in out["wep_two_body_table"] if r["m1"] == 1 and r["m2"] == -1][0]
    assert bondi["bondi_runaway"], bondi
    bondi2 = [r for r in out["wep_two_body_table"] if r["m1"] == -1 and r["m2"] == 1][0]
    assert bondi2["bondi_runaway"], bondi2
    # ++ should attract (closing)
    pp = [r for r in out["wep_two_body_table"] if r["m1"] == 1 and r["m2"] == 1][0]
    assert pp["closing"], pp
    # Bondi rule: positive attracts all; negative repels all.
    # So -- REPEL (separate). Accel a_i = -G m_j (x_i-x_j)/r^3 with m_j<0 → repulsion.
    mm = [r for r in out["wep_two_body_table"] if r["m1"] == -1 and r["m2"] == -1][0]
    assert mm["separating"], mm

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print("Wrote", OUT)
    print("Bondi +/− runaway a1_x, a2_x:", bondi["a1_x"], bondi["a2_x"])
    print("Bondi −/+ runaway a1_x, a2_x:", bondi2["a1_x"], bondi2["a2_x"])
    print("++ closing a1_x, a2_x:", pp["a1_x"], pp["a2_x"])
    print("-- closing a1_x, a2_x:", mm["a1_x"], mm["a2_x"])


if __name__ == "__main__":
    main()
