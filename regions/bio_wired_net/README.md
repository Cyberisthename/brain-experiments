# bio_wired_net

Trainable rate RNN (N=512) with fly E/I SBM wiring and/or depth-timed delays vs matched-random and dense controls.

**Prereg:** `PREREG_bio_wired_net.md` (frozen 2026-10-29 08:31:39 EDT).

```bash
python bio_wired_net.py --tune          # seeds 90-92 only
python bio_wired_net.py --eval --workers 2
python analyze_bio_wired_net.py         # RESULTS.md + figs/bio_wired_net.png
```

Primary (Bonferroni): EI_SBM / DEPTH / BOTH > RAND_MATCH on delayed XOR (d=5) and char-level CE.
