# PREREG — Male (MaleCNS v1.0) vs female (FlyWire v783) central complex as a reservoir
Written BEFORE any reservoir run on male or female CX in this folder. Only data download, loading and
edge/sign counts (below) were done; a timing check used a synthetic random matrix only.

## Data
- Male: MaleCNS v1.0 (Berg et al., Cell 189(18):5504-5526, 2026, doi:10.1016/j.cell.2026.08.015; CC-BY),
  gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/: connectome-weights-...-minconf-0.5.feather,
  body-annotations-...-minconf-0.5.feather, body-neurotransmitters-male-cns-v1.0.feather (sha256 in data_sha256.txt).
- Female: unchanged round-1 inputs (FlyWire v783 via Shiu et al. 2024 Connectivity_783.parquet + FlyWire annotations data/ann.tsv),
  loaded by the unchanged `flybrain_reservoir.load_cx()`.

## Male CX extraction (mirrors female rule)
- Female rule: all neurons with FlyWire annotation `cell_class == "CX"` (no ROI cut), induced subgraph.
- Male rule: all bodies with MaleCNS annotation `class == "CX"` (the same FlyWire-style class field), induced subgraph,
  self-loops removed (8). No ROI cut, no status filter, no synapse-count threshold (female has none either).
- Weight = synapse count (`weight`, minconf 0.5). Sign per presynaptic neuron (Dale), Shiu et al. rule as used for the female:
  gaba or glutamate -> inhibitory (-1); everything else (ACh, 5-HT, DA, OA, unclear) -> excitatory (+1).
  NT label = `consensus_nt`, falling back to `predicted_nt` when consensus is missing/"unclear".
- Counts (descriptive, done before freeze):
  - female CX: N=2,875, E=300,234 (163,416 exc / 136,818 inh), 1,360,661 synapses.
  - male CX:   N=2,950, E=439,492 (242,274 exc / 197,218 inh), 2,791,672 synapses; 292 types;
    NT labels ACh 1919, Glu 617, GABA 305, 5-HT 50, DA 24, OA 18, unclear 17.

## Size / density matching policy
- N differs by 2.6% -> no node subsampling (that would destroy real structure).
- Edge count differs by 46% (male denser; different EM/segmentation pipelines). Therefore:
  - PRIMARY male arm `M` = full male CX graph as above.
  - SECONDARY density-matched arm `MT` = male graph keeping only the 300,234 strongest edges by |weight|
    (= female E), ties broken by a fixed RNG (seed 12345). Its ER/DEG controls are built from MT.
- Every network is compared first to its OWN controls; cross-sex comparisons use null-normalized ratios.

## Substrate / tasks (unchanged code, imported from ../flybrain_reservoir.py; nothing rewritten)
LEAK 0.5, RHO 0.95 for every arm, ridge as in round 1. No hyperparameter tuning for anyone.
Tasks: NARMA-10 NRMSE (lower better), Memory capacity MC (delays 1..100, higher better), T0 MSE (lower better).
T1 is dropped: it needs adapters/*.json, which is not present in the repo (stated up front). T2/T3 untested as in round 1.

## Arms, seeds
Networks: F (female), M (male), MT (male density-matched). For each network and seed s in 0..11 (12 seeds, same as round 1):
REAL, ER (same N,E, real weight multiset), DEG (degree-preserving shuffle), built exactly as round-1 main():
null graphs from rng(1000+s) per network; task rngs s (NARMA), s+100 (MC), s+200 (T0).
F is a re-run of round 1 and doubles as a reproduction check.

## Tests (two-sided Mann–Whitney U, n=12 vs 12), Bonferroni over the 15 PRIMARY tests: alpha = 0.05/15 = 0.00333
- H1 (MC signature replicates in male): M-REAL MC > M-ER and > M-DEG. (2 tests). Prediction: yes.
- H2 (female "worse at computing" signature replicates): M-REAL NARMA and T0 worse than M-ER and M-DEG. (4 tests). Prediction: yes.
- H3 (sex difference relative to own nulls): per-seed ratio REAL/ER and REAL/DEG per task, M vs F. (6 tests).
  Prediction: no meaningful difference.
- H4 (raw M-REAL vs F-REAL per task). (3 tests). Prediction: may differ (density), not interpreted as biology alone.
A test "passes" only if p < 0.00333 AND the effect is in the stated direction. For H3/H4 a "meaningful difference"
additionally needs |difference in medians| >= 10% of the female median.
SECONDARY: same 15 tests with MT in place of M at the same alpha (robustness, not new claims).

## Verdict rules (fixed now)
- "Male CX replicates the female reservoir signature" if H1 passes both tests AND >= 3 of 4 H2 tests pass.
  "Partial" if H1 passes but H2 < 3/4; "not replicated" if H1 fails.
- "Sex-specific reservoir difference" ONLY if an H3 test is a meaningful difference in BOTH M and MT with the same sign.
  Otherwise report "no evidence of a sex difference beyond wiring density" (a null).
- Reproduction check: F means within 2% of round-1 values (MC 8.84/4.27/6.53, NARMA .504/.466/.443, T0 .0620/.0356/.0430).
  Failure is reported, not fixed.
Run once. No post-hoc tuning, no re-runs with changed settings. Null results reported as such.
