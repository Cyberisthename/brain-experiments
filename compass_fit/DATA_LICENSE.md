# Data licenses (this experiment)

All activity and connectome files used here are openly available. No login or DUA was required.

## Turner-Evans et al. 2017 (primary angular-velocity data)

- Paper: Turner-Evans, Wegener, Rouault, Franconville, Wolff, Seelig, Druckmann, Jayaraman.
  “Angular velocity integration in a fly heading circuit.” eLife 6:e23496.
  DOI: https://doi.org/10.7554/eLife.23496
  License: Creative Commons Attribution 4.0 (CC BY 4.0).
- Two-color EPG / P-EN traces and walking behavior (Dark, 1x, 2x) were downloaded
  from the author repository https://github.com/DanTurner-Evans/AngularVelocityData
  (commit on main as of 2026-11-12). That repository has no separate LICENSE file;
  the associated paper is CC BY 4.0. Only the already-converted `PEN1data.pkl`
  (~96 MB) plus the README and two Jupyter notebooks were downloaded, not the
  470 raw `.mat` files (the pickle is the author’s Python conversion of those trials).
- eLife Supplementary file 1 and 2 (recording / imaging genotype and walking
  statistics, `.docx`) were downloaded from the eLife CDN
  (`elife-23496-supp1-v2.docx`, `elife-23496-supp2-v2.docx`). They are summary
  tables, not raw traces.
- No Janelia Figshare raw-movie deposit for this 2017 paper was found. The 2020
  Turner-Evans *Neuron* ring-attractor Figshare collection is a different study
  and is not used.

## Basnak and Wilson, DANDI:000289 (cue-off EPG imaging)

- DOI: https://doi.org/10.48324/dandi.000289/0.240801.1040
- Access: dandi:OpenAccess. License: SPDX CC-BY-4.0.
- Already extracted traces (no raw movies) live in
  `/workspace/flybrain/activity_validation/data/`. This experiment does not
  re-download the ~8.7 GB NWB archives.

## Brezovec et al., DANDI:000727 (manifest only)

- DOI: https://doi.org/10.48324/dandi.000727/0.240106.0043
- Access: OpenAccess, CC-BY-4.0. 18 assets, ~609.6 GB, 9 subjects, NWB + AVI.
- Only the DANDI API version metadata and asset manifest were fetched.
  No NWB or AVI payload was downloaded.

## Neurotransmitter predictions and connectomes

- MaleCNS v1.0 body-level NT predictions already on disk:
  `/workspace/flybrain/malecns/data/body-neurotransmitters-male-cns-v1.0.feather`
  (Eckstein-style predictions released with MaleCNS). Used read-only; a compact
  CX subgraph snapshot is exported into this folder. No write into `malecns/`.
- Female FlyWire CX: `data/ann.tsv` columns `top_nt` and `top_nt_conf`, plus
  `data/Drosophila_brain_model/Connectivity_783.parquet` weights. These are the
  local FlyWire v783 annotations (NT probabilities already present, so the
  Eckstein/Zenodo tables were not re-downloaded).
