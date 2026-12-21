QK-CANCER-1 pilot. Start with PILOT_RESULTS.md, then PREREG_DRAFT.md (DRAFT, not frozen).
code/  qkc.py core; pilot_main.py (20x5 CV); perm_null.py (1000 perms); pilot_small.py (20-train regime); noisy_sim.py (FakeFez); analyze_A.py (CIs); ibm_readonly.py (read-only, no submit); test_qkc.py (numpy vs Qiskit check); pairs_scan.py (task choice, DEV only)
data/  tcga_pancan_801.npz, dev_idx.npy, holdout_idx.npy (HOLDOUT untouched), uci401.zip   results/  raw outputs   logs/
venv/  (rebuildable: qiskit, qiskit-aer, qiskit-ibm-runtime 0.40.1, sklearn)
