# AMENDMENT: CHEMFLY-NOORMAN-1 path-only crash fix

Logged: 2026-11-18 10:15:56 EST (America/New_York)

This is an infrastructure-only crash fix. It is not a scientific change.

## Why the preregistration is unchanged

The frozen prereg document (`PREREG.md` / `PREREG.frozen.md`) is bit-identical to the freeze of 2026-11-18 07:57:44 EST (America/New_York). Its sha256 remains:

`d1b3a1cb1bfb39956f1089eee9f2bf8c7386a93c54be9ee085c4c4f12d3c7a70`

No model equation, metric, seed, grid, α rule, train/held-out split, beat rule, or parameter was changed. The official net `data/chemfly_net_v783.npz` is unchanged (`cb5056bbed5fe32664773b405c5f6c5e5756c25f88322d207d155cb641406cd2`). The prereg already allows one crash-only fix, which must be logged; this note is that log.

## What crashed

Kaggle notebook `lanneryen/fly-noorman1` v1 failed after 160 s with:

`FileNotFoundError: '/workspace/flybrain/data_sources/te2020_rnaseq_gse155329/cx_receptor_panel_cpm.csv'`

raised in `chemfly_model.py` `receptor_table()` (via `run_noorman1.py` calibration `pool.map`). The RNA table path was hard-coded to a box path that does not exist on Kaggle, and the file was not in the dataset bundle. The failure happened inside forked workers, which re-used that module-level path.

## What changed (file resolution only)

Each previously hard-coded data path now resolves in this order: an env var if set and present, then the script directory (and `data/`), then a glob under `/kaggle/input/**`, then the original box path.

| File | Resolution change |
|---|---|
| `chemfly_model.py` | `cx_receptor_panel_cpm.csv` via `CHEMFLY_RNA`; `chemfly_net_v783.npz` via `CHEMFLY_NET` (script-dir `data/` still preferred). `receptor_table()` / `load_net()` call the resolver. |
| `run_noorman1.py` | Fly directory via existing `COMPASS_NOORMAN1_DATA`, plus script-dir / `/kaggle/input/**` search for `fly_377.npz`. Adds a file-existence preflight after the freeze check. |
| `build_network.py` | `FLYBRAIN_ROOT`, `FLYWIRE_ANN`, `FLYWIRE_CONNECTIONS` (data-prep only; official scoring uses the already-frozen net and does not rerun this script). |
| `data/cx_receptor_panel_cpm.csv` | Added next to the net (same bytes as the box RNA table, sha256 `0255011175148bb7fc68a4f52fe93e52048eb99a14b759be51267933f899833e`). |
| `PREREG.freeze` | `sha256` and `frozen_at` unchanged. `code_*` hashes for the three scripts above updated so the official runner will accept this path-only crash fix. Net hash unchanged. |

`run_experiment.py` already used `FLYBRAIN_ROOT` with a box fallback and is only imported here for `omega_from_angle`; it was not modified (other frozen compass_fit runs share that file).

## New code hashes in `PREREG.freeze`

- `run_noorman1.py`: `d86df611c30828e4b2f3dcfc1b604efdafec68386d66f57b20b8987e6d215d7a` (was `d7a65dc57a3f803138012c489613a870da89578195b98826c524edf587c768d1`)
- `chemfly_model.py`: `e55a3902d7bef32b439a4c4d6be86a2eac20c0d210dc06876f7723eacb29c02f` (was `f403af5b1f63efe26c031e5e39304feddc9a532e779611ee461f5b3f9684e819`)
- `build_network.py`: `4b1c3773c4c0cee6a82d5151cb5a96124f2e5e71ccd461dd2fd8c1f7076c91e8` (was `6d9df1cf41567514fa01b4079a3ae7ffb88810d5bba4a41427baca1bb367b641`)

## Diff summary

- `chemfly_model.py`: add `os`, `_resolve_file`, `_rna_path`, `_net_path`; `receptor_table` and `load_net` read through those helpers. No change to receptor math, arms, or constants.
- `run_noorman1.py`: replace the hard-coded DATA fallback with `_resolve_dir`; add `preflight_files()` and call it at the start of `main()` after `require_freeze()`. No change to kernels, grids, seeds, α, or scoring.
- `build_network.py`: resolve `ann.tsv` and `proofread_connections_783.feather` the same way. No change to `MIN_SYN`, family rules, or the saved net (this script is not rerun).

STATE-1, STATE-2, v7, and v8 copies of these files were not touched.
