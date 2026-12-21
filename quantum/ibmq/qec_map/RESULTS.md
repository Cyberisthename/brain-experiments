# Quantum Error Cartography — RESULTS (CORRECTED AUDIT)

**Date (original QPU):** Tuesday Nov 3, 2026 ~10:30–10:40 AM America/New_York  
**Audit (classical only):** Tuesday Nov 3, 2026 ~11:00 AM America/New_York — **no QPU**  
**Prereg:** [`PREREG.md`](PREREG.md)  
**Frozen script:** [`analyze_qec_frozen.py`](analyze_qec_frozen.py) (run twice; identical fingerprint)  
**Superseded writeup:** [`RESULTS_v1_superseded.md`](RESULTS_v1_superseded.md)  
**Provenance:** [`audit/PROVENANCE.md`](audit/PROVENANCE.md)

**Backend / patch / spend (unchanged hardware):** `ibm_fez`, qubits `[25, 37, 44, 45, 46, 47, 48, 57]`, **37 s** QPU, ~547 s remaining at collection.

---

## Errata (why H3 looked contradictory)

| # | Discrepancy | Cause | Resolution |
| ---: | --- | --- | --- |
| 1 | `RESULTS.md` said CET beat pairwise by 0.034 bits/shot + BIC→CET; `analyze.log` said CET **worse** (4.4711 vs 4.4667) and BIC→independent | **Two analysis passes.** Pass A (`analyze.log`, 15:36 UTC): PL CET (3 triplets) + **independent NLL in nats**. Pass B (15:38–15:39): exact-MLE CET (6 triplets) wrote RESULTS; Pass B source **not retained** on disk | Frozen exact-MLE reanalysis; independent forced to **bits** |
| 2 | Independent test NLL 3.3288 in log vs 4.8025 in RESULTS | `nll_independent` used `np.log` without `/ln(2)`. 3.3288 nats = **4.8025 bits** | Fixed in frozen script |
| 3 | Aer NoiseModel NLL missing / “circuit too wide” | Transpile mapped to **156q** backend width; Aer coupling max 29 | Patch-only 8q NoiseModel from saved calibration; held-out NLL **6.3739** |
| 4 | Prereg 2000 MI permutations; code used 1000; p≈0.000999 | Call site `nperm=1000` → p floor `1/1001` | Frozen uses **2000**; p floor `1/2001≈0.00050` |
| 5 | Report “6 triplets” vs code `max_trip=5` | Pass A capped at 5 (kept 3); Pass B / RESULTS used 6-trip exact model | Frozen: greedy BIC, safety cap 12 → **8** triplets selected |
| 6 | Crosstalk only 4 paired seeds | Design / budget | Effect large; CIs honest with **n=4**; follow-up recommended |

**H3 status:** The **v1 packaged claim** (RESULTS + archive `analyze.log`) is **WITHDRAWN as inconsistent**. Under the **frozen prereg-faithful reanalysis**, H3 **reproduces** (modest CET edge). Treat as **corrected / provisional** until an independent rerun of the frozen script.

---

## Plain-language summary (<200 words)

Hardware measurements on an 8-qubit `ibm_fez` patch are unchanged (37 s QPU). Neighbor drive raised target-pair flips ~+71% (depth 4) and ~+107% (depth 8); adjacent error-event MI stays above the permutation null at every depth (p at the 2000-shuffle floor).  

The archive conflict on the Correlated Error Tensor was analytical, not a second experiment: one pass scored independent NLL in nats and a shallow PL CET (CET lost); a later exact-MLE pass wrote the winning RESULTS and was not saved as source. A frozen script (bits-consistent NLL, 2000 perms, depth-8 holdout, greedy BIC triplets, patch Aer) run twice with one fingerprint finds CET test NLL **4.4426** vs pairwise **4.4675** vs independent **4.8025** vs Aer patch **6.3739**, BIC→CET. Edge over pairwise is real but small. Crosstalk CIs use only four seeds.

---

## Corrected tables (frozen script)

### H1 — Crosstalk (n=4 paired seeds)

| Depth | Isolated | Simultaneous | Δ (sim−iso) | 95% CI(Δ) | Rel. Δ | CI excludes 0? |
| ---: | ---: | ---: | ---: | --- | ---: | --- |
| 4 | 0.0328 | 0.0562 | 0.0233 | [0.0164, 0.0317] | 0.71 | **True** |
| 8 | 0.0471 | 0.0975 | 0.0504 | [0.0341, 0.0647] | 1.07 | **True** |

### H2 — Adjacent MI (nperm=2000)

| Depth | Mean adj MI | 95% CI | perm p | p floor |
| ---: | ---: | --- | ---: | ---: |
| 2 | 0.0174 | [0.0108, 0.0225] | 0.000500 | 0.000500 |
| 4 | 0.0396 | [0.0290, 0.0534] | 0.000500 | 0.000500 |
| 8 | 0.0742 | [0.0492, 0.1078] | 0.000500 | 0.000500 |
| 16 | 0.0528 | [0.0305, 0.0805] | 0.000500 | 0.000500 |

### H3 — Held-out NLL (bits/shot), depth-8 holdout

| Model | NLL train | NLL test | k | BIC train |
| --- | ---: | ---: | ---: | ---: |
| Independent | 4.4907 | 4.8025 | 8 | 114825 |
| Pairwise Ising (exact MLE) | 4.1493 | 4.4675 | 15 | 106171 |
| Cal indep proxy | 6.4586 | 7.0059 | — | — |
| **Aer patch NoiseModel** | — | **6.3739** | — | — |
| **CET (pair+trips, exact MLE)** | 4.1082 | **4.4426** | 23 | **105200** |

- ΔNLL CET vs indep (test): **0.3595**, 95% CI [0.3277, 0.3907]
- ΔNLL CET vs pairwise: **0.0248**, 95% CI [0.0147, 0.0352]
- BIC prefers: **cet**
- Triplets (greedy BIC): `[[0, 1, 3], [4, 5, 6], [3, 4, 5], [4, 5, 7], [2, 3, 4], [1, 3, 4], [5, 6, 7], [1, 2, 3]]`
- H3 checks: `{'cet_beats_indep_ci': True, 'cet_beats_pairwise_ci': True, 'cet_beats_aer': True, 'bic_prefers_cet': True}` → frozen `h3_win=True`
- 6-trip checkpoint (matches superseded RESULTS train/test ≈4.1138 / 4.4334): see `audit/PROVENANCE.md`
- Drift mean TVD mir↔repeat: **0.1031**

Plot: `figs/models_nll_audit.png`. Artifacts: `audit/summary_run1.json`, `results/models_audit.json`.

---

## Recommended minimal follow-up QPU (NOT run)

**Goal:** harden H1 with honest power; keep H3 classical unless new mirrors needed.

| Item | Design | Est. QPU |
| --- | --- | --- |
| Crosstalk multi-edge | ≥3 target edges × ≥12 paired seeds × depths {4,8}; iso vs neighbor-drive | ~90–150 s |
| Optional MI depth grid | +4 mirror seeds/depth if wanting tighter MI CIs | ~20–40 s |
| Reserve | leave ≥90 s monthly | — |

**Do not** re-spend QPU on CET fitting — reanalysis is classical. Priority is **more xtalk seeds/edges**.

---

## Limitations

- Open Plan, 8q patch, 37 s original budget.
- Aer patch model is calibration-depolarizing+readout, not full IBM device physics; absolute NLL is weak, ranking vs CET still informative.
- CET vs pairwise margin is **small**; prior art on correlated noise / Gibbs fields may cover similar reps — no invention claim.
- Shot-bootstrap CIs (not circuit-level) for NLL deltas.
