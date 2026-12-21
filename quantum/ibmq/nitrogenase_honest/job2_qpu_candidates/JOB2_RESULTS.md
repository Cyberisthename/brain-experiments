# JOB2 RESULTS — FBSC braid CHSH on ibm_fez

**Analyzed:** 2026-11-05T08:18:31.419662-05:00 America/New_York  
**Job:** `dbm81kl8mdtc73d7fpd0` qubits `[44, 45]`  
**QPU used / remaining:** {'remaining': 350, 'consumed': 250, 'qpu_seconds_used': 39}

## Local gate (pre-submit)
- Exact Horodecki CHSH (n=2): **2.824953** (claim 2.8250)
- Aer ideal shots S: **2.832764**
- Tsirelson 2√2: **2.828427** — ideal is below it by design

## Hardware
| Estimator | Value |
|---|---|
| S raw (no REM) | **2.6104** ± 0.0164; 95% CI [2.5774, 2.6431] |
| S REM | 2.8340 ± 0.0178; 95% CI [2.7981, 2.8695] |
| Preferred | S_raw (REM exceeds Tsirelson — over-correction) |
| Prereg verdict | **VIOLATION_on_raw** |
| QPU seconds | {'remaining': 350, 'consumed': 250, 'qpu_seconds_used': 39} — **cap was 30 s** |
| Tomo F(ideal ψ) | 0.9811 |
| Tomo F(Φ⁺) | 0.2752 |
| Tomo purity | 0.9640 |

## Honesty
Even a clear CHSH>2 here is standard Bell entanglement of a near-maximally entangled 2-qubit state (ideal 2.825 < Tsirelson 2.828). It does NOT establish new physics, nitrogenase chemistry, or that FBSC is more than a 3-parameter family.

## n=3 / n=4
n=3 needs 3 physical qubits (prepare 8-amp state, measure pair 0-1); n=4 needs 4 qubits. Deferred under 30s cap after n=2 primary.

## Budget note (important)
- **Cap was 30 s; charged 39 s** (`cap_overrun=true`).
- Cause: SamplerV2 rejected per-pub shot tuples; fallback ran all 17 pubs at 8192 shots.
- Remaining after job: **350 s** (≥ 90 s floor OK). No further JOB2 QPU submits.
- Analyze patched post-hoc only to use actual shot totals (collect hash unchanged).

## Mapping
- **n=2 (ran):** ibm_fez qubits **(44, 45)**.
- **n=3:** 3-qubit path, measure pair (0,1). Not run.
- **n=4:** 4 qubits; ideal S=2.035. Not run.
