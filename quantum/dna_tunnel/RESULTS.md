# Proton tunneling in the G–C base pair (Löwdin mechanism): small simulator-only study

Simulator only. **No IBM hardware was used and nothing was submitted.** Folder: /workspace/dna_tunnel (about 5 MB).
Code: code/ . Plots: plots/ . Raw numbers: results/ . Literature PDFs: lit/ .

## Bottom line (blunt)
- A classical computer solves this 1D model exactly in well under a second (a 2048-point grid diagonalization). A QPU run could only test whether the hardware reproduces a known answer. It cannot discover anything about DNA or cancer.
- The closed-system thermal tautomer fraction at 298.15 K is **2.44e-8**. That sits inside the 1e-9 to 1e-4 range, near the classical value (exp(-dE/kT) = 4.5e-8). It does **not** reproduce the 1.73e-4 that Slocombe et al. 2022 got from their open-system (bath) calculation. Our model has no bath, so that gap is expected.
- The qubit-sized **position grids (2 and 3 qubits) are badly wrong**: thermal fraction about 9 to 19 times too high, and the resonant-doublet gap is off by 20x to 250x.
- The **3-qubit lowest-8-eigenstate truncation** gets the thermal fraction to 2.41e-8 (1% low) and the doublet exactly, but it misses the wavepacket dynamics (max P_taut 2.8e-5 vs 1.4e-3) because states above the 8th carry the transfer.
- Noisy simulation (FakeFez snapshot): the 2-qubit exact-synthesis circuit keeps state fidelity about 0.95, and the 3-qubit one about 0.72. But the noise floor on the tautomer-side probability is about 0.04 (2q) and 0.14 (3q), while the true values are 1e-6 to 1e-7. The signal would be buried.
- **Hardware run: not worth it.**

## 1. Model and parameters
1D asymmetric double well along the proton reaction coordinate, the "back-to-back double Morse" potential of
Slocombe, Sacchi, Al-Khalili, *An open quantum systems approach to proton tunnelling in DNA*, Commun. Phys. 5, 109 (2022), Eq. 12 and Table 1
(the PES itself comes from Slocombe, Al-Khalili, Sacchi, PCCP 23, 4141 (2021), which is closed access; I used the 2022 table).

V(q) = V1 [exp(-2 a1 (q - r1)) - 2 exp(-a1 (q - r1))] + V2 [exp(-2 a2 (r2 - q)) - 2 exp(-a2 (r2 - q))]

| parameter | value (Hartree a.u.) | source |
|---|---|---|
| V1 canonical well | 0.1617 Eh | Table 1 |
| V2 tautomeric well | 0.082 Eh | Table 1 |
| a1 | 0.305 /a0 | Table 1 |
| a2 | 0.755 /a0 | Table 1 |
| r1 | -2.7 a0 | Table 1 |
| r2 | 2.1 a0 | Table 1 (printed as "r1" twice, clearly r2) |
| proton mass | 1836 a.u. | Methods |
| T | 298.15 K | Methods |

Checked against the paper: well asymmetry dE = 0.4347 eV (paper 0.435 eV); ground level E0 = 0.04905 eV above the canonical minimum (paper 0.049 eV); canonical-well frequency 0.00363 a.u. (paper 0.00367 a.u.).
**Discrepancy:** with Eq. 12 and Table 1, the barrier heights measured from the well bottoms come out as Ef = 0.638 eV and Er = 0.204 eV. The paper's text and Fig. 2 quote 0.704 eV and 0.270 eV. I checked the printed equation from the PDF image and used it as written. The quoted barriers may refer to the underlying DFT profile rather than the Morse fit. I did not adjust anything to force a match.

Assumed choices (not from the literature):
- Small-grid domain q in [-5, 4] a0 with Dirichlet walls. Reference grid: 2048 interior points on [-6, 6].
- "Tautomer side" = q > q_b, where q_b = -0.303 a0 is the barrier top.
- Initial state for dynamics: the harmonic ground-state Gaussian of the canonical well (sigma = 0.387 a0).

Discretization: second-order finite differences, as in the paper's methods. Qubit versions: position grid with 2^n points (2q = 4 points, 3q = 8 points), and a truncated basis of the lowest k = 4 or 8 eigenstates of the reference.

## 2. Exact results (reference grid)
Energy levels above the canonical minimum (eV): 0.0491, 0.1453, 0.2386, 0.3288, 0.4155, **0.4982, 0.4992**, 0.5758, 0.6144, ...
States 0–5 and 7 are localized on the canonical side. State 6 is the tautomer ground state (P_right = 1.000), and state 8 is the first excited tautomer state.

**Tunneling splitting.** States 5 and 6 form a near-resonant pair: the canonical 5th excited level and the tautomer ground level.
- Gap E6 - E5 = **0.001075 eV** (8.67 cm^-1). This is mostly detuning, because the levels are not exactly aligned.
- Tunnel coupling from the position-localized basis: **1.90e-6 eV**, so the splitting at exact resonance would be 2 x coupling = **3.80e-6 eV**.
- Detuning = 0.001075 eV, so the maximum transfer probability from the left-localized doublet state is only **1.25e-5**. Starting in that state, P(tautomer side) only moves between 0.000918 and 0.000931.
- Beat period 2 pi / gap = 3848 fs.

**Dynamics.** Starting from the canonical-well wavepacket, P(tautomer side) peaks at **1.42e-3** and averages **6.7e-4** over 0 to 8 ps. It oscillates fast and never settles, because the closed system has no dissipation. The ground state alone has P_right = 2.0e-12.

**Equilibrium tautomer fraction** (Boltzmann over eigenstates, tautomer side = q > q_b):

| T (K) | closed-system quantum Boltzmann | classical exp(-dE/kT) |
|---|---|---|
| 0 | 2.0e-12 (ground state) | ~0 |
| 200 | 8.6e-12 | |
| 298.15 | **2.44e-8** | 4.49e-8 |
| 350 | 3.25e-7 | |

Literature comparison:
- Slocombe et al. 2022 (open quantum system with a bath): tautomer occupation **1.73e-4**.
- Classical equilibrium constant: the paper says "on the order of 1e-8" (it quotes 5.4e-8); my exp(-dE/kT) gives 4.5e-8.
- So the closed 1D model lands near the classical 1e-8 and about 7000x below the 2022 open-system value. The truncated model **does not** reproduce 1.73e-4. The difference is plausibly the bath and the low-temperature correction in their treatment, but I did not re-run their open-system calculation, so I can't prove that.

### Truncation vs reference
| model | qubits | thermal tautomer fraction (298 K) | doublet gap (eV) | tunnel coupling (eV) | wavepacket max P_taut |
|---|---|---|---|---|---|
| reference, 2048 pts | – | 2.44e-8 | 0.001075 | 1.90e-6 | 1.42e-3 |
| position grid, 4 pts | 2 | 4.69e-7 | 0.264 | 2.36e-5 | 4.1e-6 |
| position grid, 8 pts | 3 | 2.22e-7 | 0.0206 | 9.9e-6 | 2.7e-7 |
| position grid, 16 pts | 4 | 4.40e-8 | 0.0855 | 7.8e-5 | 2.5e-7 |
| position grid, 32 pts | 5 | 2.53e-8 | 0.00059 | 1.3e-7 | 9.7e-8 |
| position grid, 64 pts | 6 | 2.48e-8 | 0.0188 | 1.6e-6 | 1.43e-3 |
| position grid, 256 pts | 8 | 2.44e-8 | 0.00212 | 1.88e-6 | 1.39e-3 |
| lowest 4 eigenstates | 2 | 5.7e-11 | – (no tautomer state in basis) | – | 1.5e-8 |
| lowest 8 eigenstates | 3 | 2.41e-8 | 0.001075 | 1.90e-6 | 2.8e-5 |
| lowest 16 eigenstates | 4 | 2.44e-8 | 0.001075 | 1.90e-6 | 1.14e-3 |

The doublet gap converges slowly on position grids because it is a tiny difference between two large level energies. It is still about 2x off at 256 points. The thermal fraction is within a few percent from 32 points up.

Plots: plots/potential_levels.png, plots/dynamics.png, plots/thermal_fraction.png, plots/truncation_convergence.png

## 3. Qiskit circuits (position-grid encoding, simulator only)
Versions: qiskit 2.6.3, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.40.1, run from /workspace/qk_cancer/venv read-only (nothing in qk_cancer was changed).
Backend model: FakeFez (IBM Heron, 156 qubits), calibration snapshot dated 2025-02-26. Physical qubits [0,1] and [0,1,2]. CZ errors on those pairs: 0.0102 (0–1) and 0.0038 (1–2). Readout errors: 0.0115, 0.0117, 0.0049.
Noise model: AerSimulator with the FakeFez noise model. 8192 shots per circuit.
Each circuit is state preparation of the canonical wavepacket, then U(t), then measurement.

- **Exact synthesis:** U(t) = exp(-iHt) computed with scipy, then synthesized as a unitary gate. Qiskit's own TwoQubitWeylDecomposition crashed on the 2-qubit unitaries at t = 1000 and 4000 fs, so those use my own checked QSD synthesis (code/synthesis.py). Optimization level 1 was used because levels 2 and 3 also hit that crash.
- **Check:** the noiseless transpiled circuits reproduce the target states to better than 1e-9 in fidelity (results/circuit_verification.json).
- **Trotter:** 2nd-order Trotter, split into kinetic and potential, with each piece synthesized as a generic unitary. Because the potential energies are large in atomic units, it needs many steps. Steps needed for process fidelity >= 0.99, 2nd order:

| t (fs) | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|
| 2q | 28 | 66 | 149 | 665 |
| 3q | 86 | 414 | 1719 | 4450 |

  Trotter circuits above 400 steps were not built. They would have thousands of CZ gates.

### Circuit size after transpiling to FakeFez (exact synthesis, including state prep and measurement)
| model | depth | CZ gates | noisy state fidelity (t = 500–4000 fs) | noisy P(tautomer side) | true P(tautomer side) |
|---|---|---|---|---|---|
| 2q, t = 0 | 11 | 1 | 0.988 | 0.017 | ~0 |
| 2q, t > 0 | 29 (48 at 4000 fs) | 4 (7 at 4000 fs) | 0.92–0.96 | 0.040–0.058 | 5e-8 to 4e-6 |
| 3q, t = 0 | 33 | 7 | 0.938 | 0.0085 | ~0 |
| 3q, t > 0 | 182 | 44 | 0.715–0.730 | 0.133–0.143 | 3e-8 to 2e-7 |

Trotter circuits that were built:
- 2q, 500 fs, 28 steps: depth 636, 115 CZ, noisy fidelity 0.37.
- 3q, 500 fs, 86 steps: depth 14950, 4144 CZ, noisy fidelity 0.125.

Both come out close to fully mixed, so the generic-synthesis Trotter is useless on this noise model.

Plots: plots/quantum_2q.png, plots/quantum_3q.png, plots/trotter_convergence.png

### QPU-seconds estimate (2 s + 0.00035 s per shot, one job)
- 3q only: 9 times x 2 circuit types = 18 circuits x 8192 shots = 147,456 shots, about **53.6 s**.
- 3q plus 2 readout-calibration circuits: about 59.3 s.
- 2q and 3q together: 36 circuits, about 105 s.
- Caveat: even with 8192 shots, a probability of 1e-6 means about 0.01 expected counts. The noise floor is about 0.1, so no shot count fixes this.

## 4. Limitations
- 1D effective coordinate, one proton, closed system, no environment or decoherence. The 2022 paper's 1.73e-4 comes from an open-system calculation.
- Barrier heights from Eq. 12 and Table 1 differ from the paper's quoted barriers (see section 1).
- The domain, dividing surface and initial wavepacket are my choices.
- The tautomer fraction depends on the dividing-surface definition.
- The fake backend is a snapshot from Feb 2025, not today's device. Real hardware would also have drift and crosstalk.
- Generic unitary synthesis was used for Trotter pieces, which is far from optimal. A structure-aware Trotter (diagonal phase circuits plus a kinetic term) would be much shorter, but it would not change the conclusion: the model is classically trivial, and the signal is far below the noise floor.
- The 2–3 qubit eigenstate-basis encoding was analyzed exactly but not turned into circuits. It is diagonal in its own basis, so time evolution there is just phases.
- Nothing here bears on cancer treatment. Proton tunneling in G–C is a proposed mutation mechanism, not a therapy target.

## Files
- code/dna_model.py: potential, grid, Hamiltonian
- code/exact_analysis.py: exact reference, truncations, dynamics, thermal fraction, plots
- code/quantum_sim.py: Qiskit circuits, ideal and noisy simulation, transpilation stats, QPU estimate
- code/synthesis.py: checked QSD unitary synthesis (fallback for the Qiskit crash)
- code/verify_circuits.py: checks that the transpiled circuits match the targets
- code/potential_check.py, code/explore*.py: scratch checks
- results/exact_results.json, results/quantum_results.json, results/dynamics_curves.npz, results/circuit_verification.json
- plots/*.png
