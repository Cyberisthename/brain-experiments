# SQD-SPIN — draft plan (NOT LOCKED, NOT APPROVED, NO QPU JOB SUBMITTED)

Draft written 2026-11-12 (America/New_York). Status: **draft prereg for Lanner's review**. Nothing in this folder submits to IBM.
The only IBM calls made were read-only (`fetch_backend.py`: backend properties + `usage()`).

## 0. What the pasted proposal claimed vs. what checks out

| Claim | Verdict | Evidence |
|---|---|---|
| IBM/RIKEN ran SQD on [2Fe-2S] (45 q) and [4Fe-4S] (77 q) on Heron + Fugaku | TRUE | Robledo-Moreno et al., Sci. Adv. 11, eadu9991 (2025), arXiv:2405.05068 |
| A "spin-audit" paper criticized those runs for not checking S^2 | TRUE (preprint, single author, not peer reviewed) | Vitale, ChemRxiv 10.26434/chemrxiv.15006382 (Jul 2026); code github.com/PureStateLabs/sqd-spin-referee |
| Adding an S^2 penalty H + λ(S^2 − s(s+1))^2 is a new method | FALSE | qiskit-addon-sqd already has `spin_sq=` (pyscf `fix_spin_`) and `symmetrize_spin`; the squared penalty is used in arXiv:2603.09346 and IBM's own flagship; symmetry-adapted SQD arXiv:2505.00914. The audit itself shows a diagonalization-time penalty **does not rescue** a subspace that lacks the spin-recoupling determinants — the fix must be in selection. |
| Nobody has run hardware SQD on a Co4O4 cubane | Probably true (no hit found) | Closest: open-shell Co SQD on [Co(H2O)5CO2]2+/3+ up to 50 q on ibm_pittsburgh, arXiv:2607.16389 |
| Co4O4(OAc)4(py)4 resting state is a frustrated system with singlet/triplet within meV | FALSE for the neutral resting state | All-Co(III) low-spin d6, closed shell. Our model CAS(12e,12o) FCI: natural occupations 2.000…1.9997 / 0.0003…0; lowest triplet +6.9 eV (CASCI on RHF orbitals). The small-gap physics is in the **oxidized** Co(III)2Co(IV)2 state (AF-coupled Co(IV)2, PNAS 10.1073/pnas.1701816114). |
| (24e,24o) is the natural active space | Not supported | AVAS on our model: Co 3d + μ3-O 2p → (48e,32o)=64 q; Co 3d only → (40e,28o)=56 q. (24e,24o) is an arbitrary truncation. |
| 1-layer LUCJ at 48 q ≈ 120–150 CZ, "75% of shots coherent" | FALSE | Real transpile onto today's ibm_fez target (ffsim LUCJ, heavy-hex pairs, opt level 3, bad edges avoided): **2,517 CZ, 2Q depth 460, ~48 µs**; product of CZ fidelities ≈ **0.1%**. 2 layers: 3,899 CZ. IBM's own [2Fe-2S] used 1–1.5k two-qubit gates. |
| 100k shots ≈ 55 s per job | Roughly right | Our SPECTATOR job: 36,864 shots → 10.7 s execution, billed 13 s ⇒ ≈290 µs/shot. 48-q circuit ≈ 300 µs/shot ⇒ 100k shots ≈ 30 s exec, ≈ 40–50 s billed. |
| Result would be "more accurate than CCSD(T)/DFT" / world-changing | Unsupported | No exact reference exists at 24 orbitals; SQD energies are variational upper bounds of a truncated subspace. Reinholdt et al. arXiv:2501.07231 and the 2026 audit find classical selected CI matches or beats quantum-sampled subspaces at matched dimension; the audit found IBM's released [2Fe-2S] hardware samples give **no advantage over uniform-random**. |

## 1. Hardware snapshot (read-only, 2026-11-12 ~8:37 AM EST)
- Usage: 268 / 600 s used, **332 s remaining** (rolling window 2026-10-15 → 2026-11-12 13:37 UTC).
- ibm_fez (cal 7:47 AM EST): median CZ 0.245 %, readout 1.22 %, T1 134 µs, T2 100 µs, 26 directed CZ entries ≥1 % error, CZ 68 ns, measure 1.66 µs.
- ibm_kingston (cal 6:47 AM EST): median CZ 0.187 %, T1 251 µs, T2 145 µs — cleaner today, but 42 pending jobs vs 2 on fez.
- ibm_marrakesh (cal Nov 11): median CZ 0.264 %, readout 1.76 %.
Raw: `data/backend_readonly.json`.

## 2. Transpiled LUCJ cost on ibm_fez (offline, `transpile_lucj.py`)
| orbitals | qubits | layers | CZ | 2Q depth | duration µs | Π(1−ε_CZ) |
|---|---|---|---|---|---|---|
| 8 | 16 | 1 | 242 | 62 | 8.3 | 0.58 |
| 12 | 24 | 1 | 528 | 93 | 11.8 | 0.24 |
| 12 | 24 | 2 | 916 | 215 | 23.9 | 0.12 |
| 16 | 32 | 1 | 930 | 153 | 17.8 | 0.08 |
| 20 | 40 | 1 | 1555 | 219 | 24.4 | 0.018 |
| 24 | 48 | 1 | 2517 | 460 | 48.5 | 0.001 |
| 24 | 48 | 2 | 3899 | 455 | 48.0 | 0.000006 |
Π(1−ε_CZ) ignores readout, 1q gates and idle decoherence, so it is an optimistic upper bound on the error-free shot fraction.

## 3. Local dry run (no QPU) — pipeline proven, and it already shows the trap
Instance: N2, 6-31G, R=1.6 Å, CAS(10e,12o) → 24 qubits; FCI dim 627,264. LUCJ initialized from CCSD (no variational loop).
Noise stand-in = global depolarizing with F=0.244 (from the 24-q transpile) + 1.2 % readout flips. 100k shots per arm.
Exact refs: E_FCI(S=0) = −108.877114, lowest S=1 = +60.0 mHa. CCSD error +21.2 mHa, CCSD(T) +8.6 mHa.

Uncapped subspace (`data/dryrun_n2.log`): noisy stand-in reached **0.2 mHa** — only because noise sprayed samples over 57 % of the whole FCI space (dim 356k). That is brute-force coverage, not quantum signal. Ideal (noise-free) LUCJ samples were too concentrated (dim 484, err 105 mHa).

Matched dimension 10,000 (100 α × 100 β strings; `data/dryrun_n2_12o_cap.json`):
| arm | err vs FCI (mHa) | ⟨S²⟩ | err with spin_sq=0 | ⟨S²⟩ |
|---|---|---|---|---|
| ideal LUCJ samples (dim only 289) | 98.1 | 0.175 | 101.3 | 0.052 |
| noisy stand-in (QPU proxy) | 34.9 | 0.043 | 35.9 | 0.019 |
| uniform random bitstrings | 69.9 | 0.019 | 32.6 | 0.020 |
| classical selected CI, top-k | **7.5** | 0.006 | 7.6 | 0.004 |
| oracle (top-k of exact FCI) | 7.5 | 0.006 | 7.5 | 0.004 |
Readout: at matched dimension the classical heuristic is ~5× better than any sampled arm, and with the spin penalty on, uniform random tied the QPU proxy. This is exactly the failure mode the literature reports; the hardware run must be designed so it can show it honestly.

## 4. Recommended experiment (smaller than the proposal, on purpose)
**Title:** SQD-SPIN-24: preregistered, matched-dimension, spin-audited SQD control study on a Co4O4 cubane model, 24 qubits.

- **System (primary):** idealized [Co4O4(OH)4(H2O)8]^(2+) core model (Co(III)2Co(IV)2, the catalytically relevant AF-coupled state), def2-SVP/STO-3G(H), ROHF triplet orbitals, frontier CAS(12e,12o) chosen by AVAS/Co-3d character. Exact FCI reference in this active space is cheap (≈0.85 M dets, ~1 min). Geometry is idealized, not the crystal structure — this is a method test, not a chemistry prediction. (Fallback if the 2+ SCF misbehaves: N2 CAS(10e,12o) as above.)
- **Secondary (optional, no exact ref):** CAS(16e,16o), 32 q, DMRG reference via block2 (installed) — only if the 24-q result is non-null.
- **Circuits:** 1-layer LUCJ from CCSD amplitudes (ffsim), heavy-hex interaction pairs; two circuits in ONE job: Ms=0 (singlet-seeded) and Ms=1 (triplet-seeded). Layout on fez avoiding all ≥1 % CZ edges (VF2-scored). ~528 CZ, ~12 µs each.
- **Execution:** SamplerV2, 50,000 shots per circuit (100k total), XY4 dynamical decoupling, gate twirling (32 randomizations), no session (Open plan).
- **Cost:** ≈265 µs/shot ⇒ ≈27 s execution; billed ≈32 s (×1.2 overhead seen on SPECTATOR); conservative ≈40 s. **Hard cap 60 s.** Submit only if remaining ≥ 150 s (cap + 90 s reserve). Leaves ≥ 270 s after a typical run.
- **For comparison, the proposal as written (48 q, 2×100k):** ≈60 s exec, ≈75–110 s billed, but ~0.1 % error-free shots ⇒ samples ≈ uniform noise. Not recommended.

## 5. Arms (all at the SAME subspace dimension D ∈ {2.5k, 10k, 40k}; 5 subsampling seeds each)
1. QPU samples (Ms=0 circuit; Ms=1 circuit for the triplet sector).
2. Uniform-random bitstrings, same shot count.
3. Noise stand-in (ideal LUCJ samples + depolarizing at measured F + readout flips).
4. Noise-free LUCJ samples (ffsim exact).
5. Classical selected CI (pyscf SCI) truncated to top-k strings.
6. Oracle: top-k strings of exact FCI (best possible at D).
Each arm diagonalized with (a) no spin constraint, (b) `spin_sq=0` (singlet), (c) `spin_sq=2` (triplet); triplet also from the Ms=1 sector directly.

## 6. Metrics
- E − E_FCI (mHa) per arm/D, bootstrap 95 % CI over seeds.
- ⟨S²⟩ and Var(S²) for every reported state (the audit's recommendation).
- Singlet–triplet gap per arm vs FCI gap.
- Fraction of shots with correct (Nα, Nβ); unique strings per 1k shots.

## 7. Success / failure (to be frozen before submission)
- **Quantum-signal success:** QPU arm beats uniform arm at the same D by more than the combined 95 % CI at ≥2 of 3 D values, with spin_sq=0.
- **Usefulness success (not expected):** QPU arm within the CI of, or better than, classical SCI top-k at matched D.
- **Spin success:** with spin_sq set, |⟨S²⟩ − target| < 0.01 and Var(S²) < 0.01, and the S–T gap within 5 mHa of FCI.
- **Null:** QPU ≤ uniform (within CI) ⇒ report as a replication of the audit's finding; no further QPU spend on this line.
- No post-hoc changes to D, seeds, λ, or arms after data arrive.

## 8. Honest expected outcome
Most likely: QPU samples beat uniform at no-penalty but not with the spin penalty, and classical selected CI beats both at matched dimension (as in the dry run). That would be a small, clean, preregistered control result with spin moments — useful, publishable as a short note at best, **not** a catalyst or battery breakthrough and not "beyond classical". A 48-qubit Co4O4 run on today's hardware cannot produce a trustworthy number.

## 9. Before any submit (gates)
1. Lanner approves this plan and the 60 s cap.
2. Freeze this file + `prereg_lock.json` (sha256) before building the submit script.
3. Re-read usage (must be ≥ 150 s) and today's calibration; re-transpile and abort if CZ > 650 or est. duration > 40 s.
4. Local dry run of the exact submit script with a fake backend (no submit path) passes.

## Files
- `fetch_backend.py` (read-only) → `data/backend_readonly.json`, `data/fez_target.pkl`
- `transpile_lucj.py` → `data/transpile_*.json`
- `co4o4_model.py`, `diag_cas.py` → `data/co4o4_*`, `data/diag_*`
- `dryrun.py` → `data/dryrun_*.json`, `data/samples_*.npy`
- venv: `/workspace/physics/sqd/venv` (pyscf 2.15, ffsim 0.0.86, qiskit-addon-sqd 0.14.1, block2 0.5.4, qiskit-aer)

## Open item (as of draft)
- [Co4O4]^(2+) triplet ROHF on the idealized model did not converge within 23 cycles (energy oscillating ~±5 mHa, |g|≈0.05) while the box was shared with other jobs; stopped to protect live services' memory. Next step before locking: UHF/broken-symmetry start or DIIS+damping with Co(IV) sites localized, then CAS(12e,12o) FCI for the singlet/triplet ladder. If it still fails, use N2 CAS(10e,12o) as the primary system (pipeline already proven on it).

---
# LOCKED PROTOCOL — SQD-SPIN-24 (approved by Lanner 9:28 AM EST Nov 12: "yes run the 24 qubit test capped at 60s")
Finalized 2026-11-12 ~10:00 AM EST, before any QPU job. Supersedes anything above where they differ.

**System:** N2 6-31G, R = 1.6 Å, CAS(10e,12o), 24 qubits — the recorded fallback (see `FALLBACK_DECISION.md`; Co4O4^2+ ROHF setup failed).
Exact refs (`run_n2/system_ref.json`): E(S=0, Ms=0) = −108.877114 Ha; lowest Ms=1 state (S=1, ⟨S²⟩=2.000) = −108.817076 Ha; **gap 60.04 mHa**.

**Circuits** (`run/build_system.py`): 1-layer LUCJ (ffsim), heavy-hex pairs. Ms=0: spin-balanced from RCCSD amplitudes; Ms=1 (6α,4β): spin-unbalanced from UCCSD on a stability-checked UHF. Final orbital rotation into the CAS basis. Circuit state verified equal to the ffsim state (overlap 1.000).

**Execution** (`run/submit.py --submit`): ONE job, 2 PUBs (Ms0, Ms1), 50,000 shots each, XY4 DD, gate twirling 50 × 1,000, `max_execution_time=60`.
Backend: ibm_fez unless kingston has ≥20 % lower median CZ AND <10 pending jobs. Layout: best of 20 transpiler seeds with zero CZ on edges with error ≥ 1 %. Abort if: remaining < 150 s, any job already exists today / `job_id.txt` exists, >650 CZ on either circuit, estimate > 60 s.
Dry run 9:51 AM EST (`run_n2/dryrun_submit_log.json`): fez, Ms0 430 CZ (2Q depth 60, 7.9 µs, ΠF_CZ = 0.30), Ms1 389 CZ (0.43); est. 26 s exec / 31 s billed.

**Analysis** (`run/analysis.py`, then `run/summarize.py`; run ONCE on the QPU counts):
- Arms per sector: QPU; uniform-random (50k); noise stand-in (noiseless samples kept with prob ΠF_CZ of that sector's transpiled circuit, else uniform; then 1.22 % readout flips); noiseless LUCJ samples (ffsim); classical selected CI (pyscf SCI, cutoff 5e-4) top-k strings; exact-FCI oracle top-k strings.
- D ∈ {2.5k, 10k, 40k} = k ∈ {50, 100, 200} strings per spin (`max_dim`). Sampled arms: seeds 0–4 at every D, samples_per_batch 20,000, 1 batch, 3 recovery iterations, spin symmetrization in Ms=0 only.
- Spin modes: none, and target (`spin_sq` = 0 for Ms=0, 2 for Ms=1).
- Metrics: E − E_exact (mHa, mean ± s.e. over seeds); ⟨S²⟩ and Var(S²) computed exactly by embedding each SCI vector in the full FCI space; S–T gap = E(Ms1, spin 2) − E(Ms0, spin 0) per arm and D (and the no-penalty version).
- **Criterion 1 (quantum signal):** at ≥ 2 of 3 D, Ms=0 with spin target: err(uniform) − err(QPU) > 1.96·√(se_Q² + se_U²).
- **Criterion 2 (usefulness):** at ≥ 2 of 3 D: err(QPU) ≤ err(classical SCI top-k) + 1.96·se_Q.
- **Criterion 3 (spin + gap):** at D = 40k, QPU arm: |⟨S²⟩ − target| < 0.01 and Var(S²) < 0.01 in both sectors, and |gap − 60.04 mHa| < 5 mHa.
- Null = criterion 1 fails → report as replication of the audit finding; no further QPU spend on this line.
- No changes to D, seeds, cutoffs, arms, or criteria after data arrive. If the job fails or is capped, report that; no resubmission without new approval.
