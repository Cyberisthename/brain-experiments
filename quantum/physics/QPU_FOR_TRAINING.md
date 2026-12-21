# QPU for training — audit and ranked candidates

**Written:** Monday Nov 16, 2026, 8:05 AM EST (America/New_York)  
**QPU used for this audit:** 0 s billed. One read-only `usage()` query, no jobs, no Sampler/Estimator, no submit path.  
**Status:** research only. Nothing locked, nothing approved, nothing submitted.  
**Token:** `IBM_QUANTUM_TOKEN` used only in-process for the usage query. Value not read into this file.

This note asks a narrow question: with the remaining Open-plan IBM time, is there a realistic way the QPU can *help training* of (1) the from-scratch JARVIS language model (319M teacher, ~118M distilled student, LoRA r=16 / α=32 with KL anti-forgetting, 7,077,888 trainable adapter weights) or (2) the fly-brain compass / connectome models? It is not a plan to spend, and it is not a quantum-advantage claim.

---

## 1. Fresh budget (read-only)

Queried 8:02:21 AM EST, Nov 16, 2026. Raw snapshot: `QPU_FOR_TRAINING_usage_readonly.json`.

| Item | Value |
|---|---|
| Consumed / limit | 297 s / 600 s |
| **Remaining** | **303 s** |
| Usage window | 9:02:21 AM EDT Oct 19, 2026 → 8:02:21 AM EST Nov 16, 2026 (rolling 28 days) |
| Limit reached | no |

This matches the last on-box record after SQD-SPIN-24 (`physics/sqd/run_n2/usage_after.json`, 9:57:51 AM EST Nov 12): 297 used, 303 remaining. No billed job has landed since then. The window start has rolled from Oct 15 to Oct 19; all recorded Nov 3–12 jobs are still inside the window, so the balance did not increase.

Standing rules, unchanged:

- Hard cap **≤ 40 s billed per job**.
- Leave **≥ 90 s** after any job. Spendable at most 303 − 90 = **213 s** total, and only with a fresh usage check plus explicit user approval.
- Plan with the conservative **0.70 s / circuit @ 1024 shots** (realized has often been ~0.35; SPECTATOR was 36,864 shots → 10.7 s exec, **13 s billed**, ≈290 µs/shot). Nitrogenase JOB2 overran a 30 s cap to 39 s: one global shot count, no per-pub shot tuples, dry-run must not submit.
- Sessions / iterative mid-circuit feedback are a poor fit for Open plan. Batch one job.

---

## 2. Prior work on this box (the evidence that matters)

Every QPU or QPU-adjacent study already run or designed here is small enough to simulate classically. None claimed advantage. The ones that touched *training-like* tasks (sampling, kernels, combinatorial search) are the relevant ones.

| Study | What it tested | Outcome | QPU s |
|---|---|---|---:|
| **SQD-SPIN-24** (`physics/sqd/RESULTS.md`) | 24-qubit LUCJ samples as a subspace source vs uniform, noise stand-in, noiseless LUCJ, **classical selected CI**, FCI oracle | QPU beat uniform / noise stand-in / noiseless at every D (criterion 1 passed). **Failed usefulness:** classical SCI better at every matched D (32.34 vs 19.28; 17.00 vs 7.48; 6.80 vs 1.95 mHa). Spin-variance gate also failed. Hardware noise *helped* by spreading support — not a quantum signal that beats a strong classical selector | 29 |
| **QCE v1** | Fit classical generators on ibm_fez QAOA/HEA bitstrings; use them for 8–12 node MaxCut search | Learned-from-HW did **not** beat a classical sampler that matched the same low-order stats. SA/greedy won (12-node approx. ratio 0.995 vs learned-HW 0.928 vs raw HW 0.916). Closed null: spend remaining time on noise learning, not more Correlation Engine sampling | 10 |
| **NEURON-4 QPU pilot** | 16-edge keep/cut QAOA vs brute force, SA, greedy | All of exact, SA, greedy, and *ideal* QAOA hit the same optimum 16.0 in <1 s. Hardware **not recommended** — would only measure noise on a solved instance | 0 |
| **QMS-1** | 10-bit memory config; surrogate QUBO + QAOA | Exact = greedy = SA = default. Surrogate QAOA was *worse* (0.826/0.870 vs 0.911). "Differed" is not a reason to run hardware | 0 |
| **NEURON-10 audit** | QAOA for N8 routing, N7 path search, N4 memory | On current sizes, hardware cannot plausibly beat exact classical search. Objective is a black-box eval, not a native QUBO; fitted quadratics lost fidelity (median R² 0.68, min −0.44) | 0 |
| **NEURON-QK1** | Fidelity-kernel classifier vs RBF SVM / RFF / graph, then rerun retrieval | Design only. Blocked on independently reviewed N6 labels. Cost model is n_train² circuits; even n_train=50 already overflows a 40 s cap, let alone 303 s with reserve | 0 |
| SPECTATOR-DEPHASING, QDR, QEC_MAP, EINSTEIN-Q, AUTOCARTO, EUREKA, CHSH, nitrogenase JOB2 | Device physics / entanglement checks | Useful as noise facts (Aer models overstate decoherence; neighbor-T1 explains the q45 T2* penalty once heralded). **Not training methods** | (ledger) |

Takeaway for training: when a strong classical baseline was included and the comparison was locked, **the QPU never won**. It can beat a weak control (uniform bitstrings, a too-narrow noiseless ansatz). That is not enough.

---

## 3. Why the QPU cannot train JARVIS or the compass directly

This is a size and I/O problem, not a "we have not tried the right ansatz" problem.

- **Model scale.** A 319M teacher, a ~118M student, or a 7.1M LoRA adapter is a high-dimensional SGD object. The usable NISQ register after routing and error is on the order of 10–20 noisy qubits for a shallow circuit that still has signal. You cannot load, update, or even store those weights on the QPU.
- **Data loading.** Amplitude encoding packs D classical numbers into log₂ D qubits but preparing an arbitrary state costs O(D) two-qubit gates — for anything like a token embedding or a LoRA vector this already burns the coherence budget. Surveys through 2026 (e.g. feature-encoding reviews) find that for two-qubit error rates ≳ 10⁻³, **shallow angle encoding is the only realistic option**, and it only accepts a handful of pre-computed scalar features. The training corpus, the KL teacher logits, and the fly time series cannot be loaded.
- **Time.** 303 s is a few 40 s batch jobs, not a training run. SFT3 and the 118M student each took ~2 hours on Kaggle T4s. A QPU job does not replace a single SGD step on those models.
- **Compass scale.** The compass fits already optimize a small set of continuous parameters (time constants, gains, chemical signs) against locked fly traces. That is classical least-squares / grid search on a laptop. A QPU does not help continuous ODE fitting in this budget.

So the only honest "help training" uses are **tiny auxiliary loops**: a frozen feature map, a small Boltzmann sampler, or a tiny kernel / discrete mask, whose *output* is then consumed by a classical trainer. The rest of this note ranks those loops.

---

## 4. Literature survey (2024–2026), by method family

### 4.1 Quantum kernels

Fidelity kernels k(x,x') = |⟨φ(x)|φ(x')⟩|² and projected quantum kernels (local reduced-state overlaps) are the standard NISQ ML hook: quantum circuit as a feature map, classical SVM as the trainer.

What the literature now says:

- **Exponential concentration** (Thanasilp, Wang, Cerezo, Holmes, *Nat. Commun.* 2024): under expressivity, global measurement, entanglement, or noise, kernel values pile up on a constant. Resolving them needs exponentially many shots, and a polynomially shot kernel becomes *input-independent*. Global fidelity kernels can concentrate even with a simple, unentangled embedding. Problem-agnostic deep embeddings should be avoided; projected (local) kernels are the less fragile option.
- **Classical data is a high bar.** Huang et al.'s "power of data" line, and 2025 dequantization results (RFF can match many variational and kernel QML models; *Quantum* 5, 1640, 2025, and follow-ups such as arXiv:2505.15902), mean a tuned RBF SVM or random Fourier features often *is* the quantum model, cheaper.
- **Head-to-head benchmarks are not kind.** A 2026 tabular QSVM study (arXiv:2604.18837; 970 nested-CV experiments, hardware check on ibm_fez) reports **none of 29 pairwise quantum–classical comparisons significant at α=0.05**. Dataset choice dominated variance; the best classical kernel was RBF, whose eigenspectrum the quantum maps missed. Kernel-target alignment produced one competitive point at ~2000× cost. This is the "29 comparisons" benchmark previously marked unverified in the QK1 draft; the arXiv abstract is now on record.

**Can it beat classical in 303 s?** Not for a useful train set. QK1's own cost model: n_train(n_train−1)/2 + n_test n_train pair circuits. At the conservative 0.70 s/circuit @1024 shots, **n_train=8, n_test=8, 512 shots, one repeat** is already ~32–36 s; n_train=20 overflows a 40 s cap, and n_train=50 overflows the whole remaining balance. A toy kernel on ≤8–10 points cannot move JARVIS CE, CWR, or a compass gain. It can only be a method test, and the 2024–2026 evidence says it will probably tie or lose to RBF/RFF.

### 4.2 Quantum-enhanced sampling for Boltzmann / energy-based models

This is the most serious "training" story in the literature.

- **QeMCMC** (Layden et al., *Nature* 2023): a quantum evolution proposes a new Ising configuration; a classical Metropolis step accepts or rejects, so the chain still converges to the *correct* Boltzmann law even with hardware noise. IBM hardware demo used up to **10 spins**, with a larger estimated spectral gap than local or uniform classical proposals at low temperature (at high temperature, noise made it look like uniform). Simulations suggested a cubic-to-quartic iteration speedup that is **empirical, not proven**, and only interesting if it survives at sizes where classical MCMC actually struggles.
- **2025–2026 extensions** (coarse-grained QeMCMC, *Phys. Rev. Research* 7, 013231, 2025; neural-surrogate / divide-and-conquer hardware demos, incl. a Nov 2026 IBM Heron r2 report, arXiv:2611.05883) try to stretch this to hundreds or thousands of variables by sampling *subblocks* and training a classical surrogate proposal. Those larger claims are about autocorrelation of a surrogate chain, not "we trained a better LLM." They also spend far more than 40 s and need many iterative samples.
- **Quantum Boltzmann machines.** Sample-complexity results (e.g. *Commun. Phys.* 2024) exist, and small QBM / quantum-assisted RBM demos continue, but hardware training still looks like hours of sampling versus minutes classically, on tiny models. 303 s is not a QBM training budget.

**Can it beat classical in 303 s?** Only as a **10–16 spin mixing test**, where exact Boltzmann is still computable, so a win would be scientific (proposal quality) rather than a training speedup. At that size, classical MCMC and even enumeration are cheap. QCE v1 already showed that *using* ibm_fez samples as a search prior did not beat matched classical samplers. A QeMCMC test is still worth distinguishing from QCE: the metric must be Metropolis-corrected distance to the true Boltzmann law (or ESS / spectral gap), not "MaxCut from raw bitstrings." For a 118M student or a continuous compass fit, this does not replace SGD.

Open-plan constraint: true step-by-step MCMC needs one circuit per proposal in sequence. That does not fit 40 s of queue-and-batch billing. The feasible experiment is a **batched proposal kernel**: several locked start states × a few evolution times, one job, then classical Metropolis using the measured proposal.

### 4.3 QAOA for hyperparameter, architecture, or pruning search

The mapping is always the same: bits = keep/cut this LoRA block, this synapse, this HP bin; energy = a QUBO proxy of val loss or a fly motif score; QAOA (p=1–2) samples low-energy bitstrings.

Why this keeps failing here, and in the literature:

- **The real objective is not a QUBO.** N8 packet-vs-accuracy and JARVIS val CE are black-box. QMS showed a fitted quadratic surrogate can have terrible fidelity and can make QAOA *worse* than the default.
- **If the bit-width is small enough for noisy p=1 QAOA (≲16), exact search already wins.** N4 pilot and N10 audit: 2^16 evals in <1 s; ideal QAOA only ties.
- **If the bit-width is large enough that SA and exact search disagree, shallow noisy QAOA on heavy-hex is unlikely to beat SA.** Pelofske et al. (2023) found D-Wave annealing beat IBM QAOA on native 127-qubit Ising instances; simulated annealing remains a strong baseline.
- **Published "quantum pruning" is not this hardware.** Wang et al., "Is Quantum Optimization Ready?" (arXiv:2505.16332, 2025) used **D-Wave adiabatic annealing**, not IBM gates, and even then only coarse CNN filter/channel QUBOs (LeNet-scale), not 118M LoRA training. Adaptive VQC pruning papers prune *quantum* circuits, not JARVIS.

**Can it beat classical in 303 s?** No, not on any search space we would actually use to train JARVIS or a compass. Conditions already written in NEURON-10 still hold: do not propose hardware unless exact search is infeasible *and* ideal-sim QAOA beats equal-budget SA on held-out data *and* noisy-Aer keeps the edge. None of those is true today.

### 4.4 Quantum random features

A 2026 proposal (arXiv:2601.21746, QRF / QDRF) makes this explicit: skip variational kernel training, use a *fixed* shallow random circuit (Z-rotation encoding plus random permutations or a short Ising evolution) as a reservoir, and train only a classical linear head — the quantum analogue of Rahimi–Recht random Fourier features. Simulated Fashion-MNIST was comparable to classical RFF; the authors note that a literal RFF-equivalent feature construction can still be exponentially costly, and their "advantage" is not a demonstrated wall-clock win on hardware.

The other half of the literature cuts the other way: RFF is currently the main *dequantization* tool for variational and kernel QML (Landman et al. 2022; *Quantum* 2025; arXiv:2505.15902). A matched-dimension classical RFF is the baseline a QRF experiment must beat, and it is a strong one.

**Why this still ranks well for *this* budget:** cost is **one circuit per example**, not one per pair. A 24+16 split plus readout cal, 8 qubits, 1024 shots, fits a 40 s cap (~31 s conservative). It is the cheapest training-adjacent test: features go into a classical trainer, no QPU in the inner SGD loop, no n² blowup. A win is still unlikely, but one job can falsify the idea cleanly.

### 4.5 Quantum annealing-style optimization on gate hardware

IBM has no annealer. "Annealing" here means digitized QA / long QAOA, possibly with counterdiabatic pulses. Depth grows with the number of Trotter steps; on ibm_fez that runs straight into the same CZ-fidelity wall documented in the SQD transpile table (24 q, 1-layer LUCJ: ΠF_CZ ≈ 0.24; 48 q: ≈ 0.001). For training-sized QUBOs this is strictly worse than running the same QUBO classically (SA, or a real annealer if one had D-Wave access — we do not). **Rejected as a spend family.**

### 4.6 Data-loading costs (a constraint, not a candidate)

Anything that requires loading JARVIS activations, token embeddings, or long fly traces into amplitudes is dead on arrival in 303 s. Allowed input: a locked, tiny table of already-computed classical features (≤8–10 scalars per example) or a locked Ising/QUBO of ≤16 bits derived from fly wiring or a discrete training policy. That constraint is why the top 3 below are all *auxiliary* tests.

---

## 5. Ranking: top 3 by expected value per QPU second

Expected value here is not "likely training gain." For all three, the probability that JARVIS val CE, CWR, or compass gain_slope actually improves because of the QPU is **very low**. The ranking is: (information from a preregistered, falsifiable, training-adjacent test) / (billed seconds), with a small bonus for methods the 2024–2026 literature still treats as live, and a penalty for ideas this box has already null-tested.

Standing decision rule, copied from N10/QK1 and applied to all three: **no further QPU** unless the hardware arm beats the best locked classical baseline on the preregistered metric, with the stated margin, and the estimated cost still fits 40 s / 90 s reserve. Differing from classical is not enough (QMS-1 lesson). A pass is a noise-check plus a license to *consider* a second job, not an advantage claim and not a live JARVIS promotion.

### Rank 1 — Quantum random features (frozen circuit + classical head)

**Why this rank.** Lowest cost, one circuit per example, output plugs into a classical trainer, not already run on this box, and it is the only method whose circuit count stays compatible with a 40 s cap at a dataset size that can support a locked train/test split. Highest information per second, even if the expected winner is classical RFF.

**Honest verdict on beating classical:** unlikely. Prior: RFF dequantization papers; QRF-2026 itself mostly *matches* RFF in simulation.

**Scope (what it is and is not).** An 8-qubit fixed random feature map over a **locked, already-labeled, ≤8-feature toy classification** drawn from fly connectome tables already on box (e.g. cell-class or chemical-identity from degree / partner histograms / simple morphology scalars). Not N6 / QK1 (still blocked). Not used to train or promote JARVIS, and not wired into compass defaults.

**Small preregisterable test (DRAFT — not locked, not approved, do not submit).**

- Freeze the example list, features, and grouped train/test split (24 train / 16 test, or similar) and hash them *before* any classical fit or QPU job. Same split for every arm.
- QPU arm: angle-encode the 8 features (RY), 2–4 layers of a **frozen** random heavy-hex-native interaction (seed locked), measure all qubits, 1024 shots. Feature vector = Z expectations, plus a predeclared subset of nearest-neighbor ZZ. 24+16 data circuits + 4 readout-cal = **44 circuits**.
- Classical head: logistic regression or linear SVM on those features, 40 hyperparameter draws, seed protocol locked. Head is trained only on train, scored only on test.
- **Classical baselines (mandatory, equal HP budget):** (B1) logistic on the raw 8 features; (B2) Rahimi–Recht RFF with feature dimension matched to the quantum feature vector, same head; (B3) RBF SVM on the raw features.
- Metrics: test accuracy / macro-F1, 95% CI, calibration. Secondary: wall time, billed seconds.
- **Gate to ever propose a second job:** quantum+head test score beats the *best* of B1–B3 by ≥ 2 pp absolute, direction repeats in ≥ 8/10 split or feature-seed repeats (the repeats after the first are **simulator or already-collected bitstrings**, not extra QPU), and a noisy-Aer + shot-noise replay with a saved fez model does not wipe the gap. Otherwise: **not worth more hardware.**

**QPU-seconds estimate:** 44 × 0.70 = **30.8 s conservative**; realized-rate ~16–20 s; **cap 40 s**. Fits 90 s reserve (would leave ≳ 263 s). One job, ibm_fez or the then-least-busy Heron, no session.

### Rank 2 — Quantum-enhanced MCMC proposals for a tiny Boltzmann / Ising

**Why this rank.** Best literature case that QPU sampling can help a *training-like* inner loop (EBM / Ising / discrete posterior). Distinct from QCE (Metropolis-corrected Boltzmann accuracy, not raw-sample MaxCut). Directly relevant if we ever want a discrete fly-wiring sampler or a Boltzmann regularizer. Lower EV than QRF because (a) this box already saw HW samples lose to matched classical generators, (b) at 10–16 spins exact and classical MCMC are cheap, so a win would not speed up JARVIS or compass training, and (c) true iterative MCMC does not fit Open-plan batching, so the test is a compromise (batched proposal kernel).

**Honest verdict on beating classical:** possible on a *proposal-quality* metric at low temperature, following Layden 2023, but **not** likely to beat a strong classical MCMC/SA baseline on a downstream training or compass metric in 303 s. Do not use a fitted QUBO surrogate of JARVIS val loss (QMS-1 failure mode). Use an energy that is *natively* quadratic.

**Scope.** A locked n=10 Ising (exact Boltzmann is a 1,024-state sum) built from a fly recurrent motif already in the connectome tables (signed / binned Delta7–EB or ring-cell interactions with a quadratic data-fit or motif energy). Not a LoRA-mask surrogate unless a pre-registered quadratic fit first hits a high, locked R² on a dev split — assume fly-native Ising by default.

**Small preregisterable test (DRAFT — not locked, not approved, do not submit).**

- Freeze J, h, temperature β, and 10 diverse start bitstrings, with hashes, before any chain is run.
- QPU arm (one job): for each of 10 starts × 3 locked evolution times, apply a shallow transverse-field (or QAOA-mixer) proposal, 1024 shots → **30 circuits + 4 readout-cal = 34 circuits**. Classically build the empirical proposal kernel and run Metropolis, so the chain's stationary law is still the target Boltzmann (Layden correction).
- **Classical baselines, equal proposal budget:** local Gibbs / Kawasaki; uniform proposals + Metropolis; simulated annealing at the same β schedule; exact Boltzmann (reference, not a budget-matched competitor).
- Metrics (locked): TVD and energy-histogram κ-divergence to exact Boltzmann vs proposal count; effective sample size; mean acceptance. Downstream, optional and **secondary**: one predeclared compass or motif scalar computed from samples. A downstream win without a Boltzmann-TVD win does not count (prevents fishing).
- **Gate:** hardware-corrected TVD (or ESS) beats the best classical MCMC baseline at equal proposal count, with a predeclared margin (e.g. TVD lower by ≥ 0.05 and a bootstrap interval that excludes 0), *and* the noisy-Aer replay is not worse than HW by enough to blame a one-day calibration fluke. Downstream compass/motif improvement alone is not enough. Otherwise: **not worth more hardware.** This does not authorize a larger (n>16) job; that would need its own prereg and a classical method that has already failed at that size.

**QPU-seconds estimate:** 34 × 0.70 = **23.8 s conservative**; realized ~12–16 s; **cap 40 s**. Fits reserve (would leave ≳ 270 s). One job.

### Rank 3 — Tiny projected / fidelity quantum kernel (not full QK1)

**Why this rank.** It is the designed NEURON-QK1 idea, and the only other standard QML hook, but the cost is n² and the 2024–2026 kernel literature is pessimistic (concentration + no significant wins in the 29-comparison benchmark). Full QK1 remains blocked on N6 labels and is **far over budget**. A toy kernel on 8+8 points is still a valid falsification test, just less information per second than QRF and less distinct from it if one uses a projected (local) kernel.

**Honest verdict on beating classical:** unlikely, especially for a global fidelity kernel. If this is ever run, use a **projected** kernel (local Pauli features, classical RBF/linear on those) rather than a deep fidelity kernel, per Thanasilp et al. 2024.

**Scope.** Same locked fly toy table as Rank 1 if that split exists; otherwise a new hashed 8-train / 8-test split of the same kind. Still not N6, not live JARVIS.

**Small preregisterable test (DRAFT — not locked, not approved, do not submit).**

- Preferred arm **PQK**: per example, the same style of local Z/ZZ measurements as QRF, then a classical kernel on those features. Circuit count matches Rank 1 (~40–44 circuits @1024). If Rank 1 is already run, **do not spend a second job** just to change the head — reuse the bitstrings and evaluate PQK offline.
- Optional arm **fidelity QSVM**, only if Rank 1/PQK is skipped and one still wants a pairwise-kernel test: n_train=8, n_test=8, 512 shots, one repeat, shallow angle + one ZZ ring (the QK1 sketch). Pair circuits = 8·7/2 + 8·8 = 92, plus 4 cal = **96 circuits**. 96 × 0.35 s (@512 shots) = **33.6 s conservative**. Do not raise n or repeats; that breaks the cap.
- **Classical baselines:** L0 logistic, K1 RBF SVM, K2 RFF linear, all on the same raw features and split, 40 HP configs (QK1's matched-budget rule).
- Metrics: test macro-F1 / accuracy, ECE. No retrieval rerun (N6 is blocked).
- **Gate:** same spirit as QK1's decision gate, cut down to this toy: kernel arm beats the best of L0/K1/K2 by ≥ 2 pp on the locked test set, and a shot-noise + depolarizing replay at the planned depth does not wipe it. Otherwise no hardware follow-up. A toy-set win does **not** unlock full QK1 or any JARVIS change.

**QPU-seconds estimate:** PQK **~31 s** (or **0 s extra** if Rank 1 bitstrings are reused); fidelity toy **~34 s** conservative, cap 40 s. Either fits reserve. At most one kernel job, never both.

---

## 6. Rejected as training uses (do not spend)

| Idea | Why rejected |
|---|---|
| Train or fine-tune 319M / 118M / 7.1M LoRA **on** the QPU | Cannot load weights or data; 303 s is not a training run |
| QAOA / digitized QA for LoRA-module, HP, or pruning search | N4, QMS, N10 already answered at feasible sizes; surrogate QUBOs are untrustworthy; published quantum pruning used D-Wave, not IBM gates |
| Full NEURON-QK1 hardware kernel | Blocked on N6 labels; n_train=50 already exceeds the budget |
| Train a quantum Boltzmann machine or deep Born machine | Gradient-estimation sample counts exceed 303 s; classical RBM/SA is faster at this scale |
| SQD-style quantum sampling as a generative trainer | Already lost to classical selected CI at matched dimension |
| More QCE-style "learn a sampler from HW bitstrings and search with it" | Already a locked null (QCE v1) |
| QPU as a random-number source or SGD noise / dropout | Classical PRNG and dropout are cheaper and controllable |
| Amplitude-encoded VQC student of JARVIS | Data-loading and barren-plateau costs; RFF dequantization applies |
| Physics leftover jobs (FREQ-TELEGRAPH, NOISE-MODEL GAP, more SPECTATOR) | Valid *device* science, not training. Out of scope for this note |

A better use of *classical* effort than any of the above: more KL + replay (the actual anti-forgetting lever), longer student training, and compass measurement-model fixes. Those do not need the QPU.

---

## 7. Honest overall verdict

**No method reviewed here is likely to beat a strong classical baseline, within 303 s, in a way that improves JARVIS training or a fly-compass fit.**

The remaining 303 s is enough for one or two 40 s falsification jobs, not for a training campaign. The QPU has already been a better *weak-control beater* than a *strong-baseline beater* (SQD, QCE). Literature from 2024–2026 (kernel concentration and dequantization, QeMCMC limited to ~10 hardware spins, QAOA trailing SA / annealers on noisy devices, data-loading costs) points the same way.

If QPU time is ever spent in the name of training, spend it on **Rank 1 (quantum random features, ~31 s conservative)** as a single locked test against RFF/RBF, or on **Rank 2 (batched QeMCMC, ~24 s)** if the scientific interest is Boltzmann sampling rather than a classifier. Rank 3 should reuse Rank 1 shots if possible. None of these is approved by this document. None should touch the live JARVIS service, the frozen NEURON packages, or compass defaults.

---

## 8. Sources (selected)

**On box.** `physics/sqd/RESULTS.md`, `PLAN.md`; `jarvis/neuron/neuron10_qreason/RESEARCH.md`, `BUDGET.md`, `PREREG_DRAFT.md`; `jarvis/neuron/neuron_qk1/PREREG_DRAFT.md`, `qk1/cost.py`; `jarvis/neuron/neuron4_qpu/RESULTS.md`; `jarvis/neuron/qms/`; `physics/next_qpu/CANDIDATES.md`, `RESULTS.md`; `ibmq/qce_v1/RESULTS.md`; usage snapshots cited above.

**Literature.** Thanasilp et al., *Nat. Commun.* 15, 2024 (kernel concentration); tabular QSVM benchmark, arXiv:2604.18837 (2026, 29 comparisons); RFF dequantization, *Quantum* 5, 1640 (2025) and arXiv:2505.15902; QRF, arXiv:2601.21746 (2026); Layden et al., *Nature* 619, 282 (2023) and CG-QeMCMC, *Phys. Rev. Research* 7, 013231 (2025); neural-surrogate QeMCMC, arXiv:2611.05883 (Nov 2026); Wang et al., arXiv:2505.16332 (2025, D-Wave CNN compression); Pelofske et al., arXiv:2301.00520 (QA vs QAOA vs SA); data-encoding surveys, arXiv:2606.05387 and arXiv:2507.08379; Huang et al. on the power of data in QML.

---

*End of audit. No job submitted. No recommendation to spend without a later, user-approved, frozen prereg and a fresh usage check.*
