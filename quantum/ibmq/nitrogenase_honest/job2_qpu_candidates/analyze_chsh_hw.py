#!/usr/bin/env python3
"""
Frozen analysis for JOB2 CHSH hardware job.
- Invert 4x4 readout confusion from CAL_* pubs
- REM-corrected CHSH ± bootstrap CI
- Linear-inversion 2-qubit tomography → fidelity to ideal |ψ⟩
No axis re-optimization.
"""
from __future__ import annotations

import json, math, hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import sys

ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AUDIT = ROOT / "audit"

sys.path.insert(0, "/workspace/chatbot/docs/artifacts/quantum_likeness")
from likeness_probes import OWNER_SEED, fbsc_braid_state  # noqa: E402

TSIRELSON = 2 * math.sqrt(2)
PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def counts_to_prob_vec(counts, shots, order=("00", "01", "10", "11")):
    # qiskit bitstring: rightmost = clbit 0 = qubit 0 → string is q1q0
    p = np.zeros(4)
    idx = {"00": 0, "01": 1, "10": 2, "11": 3}
    for k, v in counts.items():
        b = str(k).replace(" ", "")[-2:].zfill(2)
        p[idx[b]] += v
    if shots is None:
        shots = p.sum()
    return p / max(shots, 1), int(shots)


def build_confusion(cal_entries):
    """Rows = prepared ideal (00,01,10,11), cols = measured."""
    M = np.zeros((4, 4))
    order = ["00", "01", "10", "11"]
    idx = {s: i for i, s in enumerate(order)}
    for e in cal_entries:
        ideal = e["ideal"]
        p, _ = counts_to_prob_vec(e["counts"], e["shots"])
        M[idx[ideal], :] = p
    # each row should sum ~1
    return M


def apply_rem(counts, shots, M_inv):
    p, sh = counts_to_prob_vec(counts, shots)
    p_corr = M_inv @ p
    p_corr = np.clip(p_corr, 0, None)
    s = p_corr.sum()
    if s > 0:
        p_corr /= s
    return p_corr, sh


def E_from_probs(p):
    # p over 00,01,10,11 as q1q0; Z⊗Z: (+1) same bits, (-1) different
    # 00:+, 01:-, 10:-, 11:+
    return float(p[0] - p[1] - p[2] + p[3])


def bootstrap_S(chsh_entries, M_inv, n_boot=2000, seed=20261105):
    rng = np.random.RandomState(seed)
    # rebuild multinomial from REM probs each time from raw counts
    raw = []
    signs = []
    for e in chsh_entries:
        p, sh = counts_to_prob_vec(e["counts"], e["shots"])
        raw.append((p, sh, e["sign"]))
        signs.append(e["sign"])
    S0 = 0.0
    terms = {}
    for e, (p, sh, sign) in zip(chsh_entries, raw):
        pc = M_inv @ p
        pc = np.clip(pc, 0, None); pc /= pc.sum() if pc.sum() else 1
        E = E_from_probs(pc)
        terms[e["tag"]] = E
        S0 += sign * E

    boots = []
    for _ in range(n_boot):
        S = 0.0
        for p, sh, sign in raw:
            c = rng.multinomial(sh, p)
            pb = c / sh
            pc = M_inv @ pb
            pc = np.clip(pc, 0, None); s = pc.sum()
            if s > 0:
                pc /= s
            S += sign * E_from_probs(pc)
        boots.append(S)
    boots = np.array(boots)
    return S0, terms, float(boots.std(ddof=1)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def tomo_rho(tomo_entries, M_inv):
    """Linear inversion: ρ = 1/4 Σ_{ij} ⟨σi⊗σj⟩ σi⊗σj with i,j in IXYZ but we only measured XYZ×XYZ.
    Include II = 1; missing I⊗P and P⊗I from marginals of ZP etc.
    """
    # collect expectations for all P⊗Q with P,Q in XYZ from REM-corrected probs
    exp = {}
    for e in tomo_entries:
        b0, b1 = e["basis"]
        p, _ = apply_rem(e["counts"], e["shots"], M_inv)
        # ⟨B0⊗B1⟩ = p00 - p01 - p10 + p11 after rotating to Z (already done by basis change)
        exp[(b0, b1)] = E_from_probs(p)
        # marginals for single-qubit: from same shots
        # ⟨B0⊗I⟩ = (p00+p01) - (p10+p11)  wait: after basis, Z on q0: z0 = 1 if bit0=0
        # p indexed 00,01,10,11 = q1q0
        pz0 = (p[0] + p[2]) - (p[1] + p[3])  # q0 outcome
        pz1 = (p[0] + p[1]) - (p[2] + p[3])  # q1 outcome
        exp[(b0, "I")] = float(pz0)
        exp[("I", b1)] = float(pz1)
    exp[("I", "I")] = 1.0

    rho = np.zeros((4, 4), dtype=complex)
    for i in "IXYZ":
        for j in "IXYZ":
            if (i, j) not in exp:
                continue
            rho += exp[(i, j)] * np.kron(PAULI[i], PAULI[j])
    rho /= 4.0
    # symmetrize / project to PSD lightly
    rho = 0.5 * (rho + rho.conj().T)
    w, V = np.linalg.eigh(rho)
    w = np.clip(w, 0, None)
    if w.sum() > 0:
        w /= w.sum()
    rho = (V * w) @ V.conj().T
    return rho, exp


def fidelity(psi, rho):
    return float(np.real(psi.conj() @ rho @ psi))


def main():
    counts = json.loads((DATA / "counts_chsh_hw.json").read_text())
    meta = json.loads((DATA / "job_meta.json").read_text())
    local = json.loads((DATA / "local_gate.json").read_text())

    def _fix_shots(c):
        c = dict(c)
        c["shots"] = int(sum(c["counts"].values()))
        return c
    counts = [_fix_shots(c) for c in counts]
    cal = [c for c in counts if c["kind"] == "cal"]
    chsh = [c for c in counts if c["kind"] == "chsh"]
    tomo = [c for c in counts if c["kind"] == "tomo"]

    M = build_confusion(cal)
    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        M_inv = np.linalg.pinv(M)

    S_raw = 0.0
    raw_terms = {}
    for e in chsh:
        p, _ = counts_to_prob_vec(e["counts"], e["shots"])
        E = E_from_probs(p)
        raw_terms[e["tag"]] = E
        S_raw += e["sign"] * E

    S_rem, rem_terms, sig, lo, hi = bootstrap_S(chsh, M_inv)

    # raw bootstrap CI (preferred when REM > Tsirelson)
    import numpy as _np
    _rng = _np.random.RandomState(20261105)
    _boots = []
    _raw = []
    for e in chsh:
        p, sh = counts_to_prob_vec(e["counts"], e["shots"])
        _raw.append((p, sh, e["sign"]))
    for _ in range(2000):
        S = 0.0
        for p, sh, sign in _raw:
            pb = _rng.multinomial(sh, p) / sh
            S += sign * E_from_probs(pb)
        _boots.append(S)
    _boots = _np.array(_boots)
    S_raw_sig = float(_boots.std(ddof=1))
    S_raw_lo, S_raw_hi = map(float, _np.quantile(_boots, [0.025, 0.975]))
    rem_exceeds_tsirelson = bool(S_rem > TSIRELSON + 1e-6)
    if rem_exceeds_tsirelson:
        # REM can overshoot Tsirelson; score the prereg on unmitigated S
        verdict = (
            "VIOLATION_on_raw" if (S_raw - 1.96 * S_raw_sig) > 2
            else ("INCONCLUSIVE" if S_raw > 2 else "NO_VIOLATION")
        )
    else:
        verdict = (
            "VIOLATION" if (S_rem - 1.96 * sig) > 2
            else ("INCONCLUSIVE" if S_rem > 2 else "NO_VIOLATION")
        )

    psi = fbsc_braid_state(OWNER_SEED, 2)
    rho, exp = tomo_rho(tomo, M_inv)
    F = fidelity(psi, rho)
    # also F to Phi+
    phi = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
    F_bell = fidelity(phi, rho)

    # purity
    purity = float(np.real(np.trace(rho @ rho)))

    report = {
        "analyzed_et": datetime.now(ET).isoformat(),
        "analyze_sha256": sha256_file(Path(__file__)),
        "job_id": meta.get("job_id"),
        "qubits": meta.get("qubits"),
        "usage": meta.get("usage_after"),
        "exact_CHSH": local["CHSH_Horodecki_exact"],
        "Aer_ideal_S": local["Aer_ideal_S"],
        "Tsirelson": TSIRELSON,
        "readout_confusion_M": M.tolist(),
        "S_raw": S_raw,
        "S_raw_bootstrap_sigma": S_raw_sig,
        "S_raw_CI95": [S_raw_lo, S_raw_hi],
        "S_REM": S_rem,
        "S_REM_bootstrap_sigma": sig,
        "S_REM_CI95": [lo, hi],
        "REM_exceeds_Tsirelson": rem_exceeds_tsirelson,
        "preferred_estimator": "S_raw" if rem_exceeds_tsirelson else "S_REM",
        "cap_s": 30,
        "cap_overrun": bool((meta.get("usage_after") or {}).get("qpu_seconds_used", 0) > 30),
        "raw_terms": raw_terms,
        "rem_terms": rem_terms,
        "verdict_prereg": verdict,
        "tomo_fidelity_to_ideal_psi": F,
        "tomo_fidelity_to_Phi_plus": F_bell,
        "tomo_purity": purity,
        "honesty": (
            "Even a clear CHSH>2 here is standard Bell entanglement of a near-maximally "
            "entangled 2-qubit state (ideal 2.825 < Tsirelson 2.828). It does NOT establish "
            "new physics, nitrogenase chemistry, or that FBSC is more than a 3-parameter family."
        ),
        "n3_n4_mapping_not_run": (
            "n=3 needs 3 physical qubits (prepare 8-amp state, measure pair 0-1); "
            "n=4 needs 4 qubits. Deferred under 30s cap after n=2 primary."
        ),
    }
    (DATA / "analysis_chsh_hw.json").write_text(json.dumps(report, indent=2))

    md = f"""# JOB2 RESULTS — FBSC braid CHSH on ibm_fez

**Analyzed:** {report['analyzed_et']} America/New_York  
**Job:** `{report['job_id']}` qubits `{report['qubits']}`  
**QPU used / remaining:** {report['usage']}

## Local gate (pre-submit)
- Exact Horodecki CHSH (n=2): **{local['CHSH_Horodecki_exact']:.6f}** (claim 2.8250)
- Aer ideal shots S: **{local['Aer_ideal_S']:.6f}**
- Tsirelson 2√2: **{TSIRELSON:.6f}** — ideal is below it by design

## Hardware
| Estimator | Value |
|---|---|
| S raw (no REM) | **{S_raw:.4f}** ± {S_raw_sig:.4f}; 95% CI [{S_raw_lo:.4f}, {S_raw_hi:.4f}] |
| S REM | {S_rem:.4f} ± {sig:.4f}; 95% CI [{lo:.4f}, {hi:.4f}] |
| Preferred | {"S_raw (REM exceeds Tsirelson — over-correction)" if rem_exceeds_tsirelson else "S_REM"} |
| Prereg verdict | **{verdict}** |
| QPU seconds | {report['usage']} — **cap was 30 s** |
| Tomo F(ideal ψ) | {F:.4f} |
| Tomo F(Φ⁺) | {F_bell:.4f} |
| Tomo purity | {purity:.4f} |

## Honesty
{report['honesty']}

## n=3 / n=4
{report['n3_n4_mapping_not_run']}
"""
    (ROOT / "JOB2_RESULTS.md").write_text(md)
    print(json.dumps({k: report[k] for k in (
        "S_raw", "S_REM", "S_REM_CI95", "verdict_prereg",
        "tomo_fidelity_to_ideal_psi", "usage", "job_id")}, indent=2))


if __name__ == "__main__":
    main()
